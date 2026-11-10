"""P4 runtime only: frozen P3 weights, causal X1, one existing native GRU core.

No trainer/StageStore imports, fitting, old evidence writes, or raw reads on
import/freeze. The CLI admits real reads only after a matching external review.
"""
from __future__ import annotations

import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import time

# Windows: load the system MSVC runtime before PyArrow can load its bundled DLL.
import lightgbm as lgb
import torch
import numpy as np
from scipy.signal import lfilter

from .research import ROOT, EVIDENCE, canonical_hash, expanded_features, file_hash, versions, utc_now, write_json
from .research_gru import NativeGRUPredictor, DEFAULT_LIBRARY, build_model, _parameters
from .research_lgb import load_lgb, _native_runtime_binding
from .research_ridge import RidgeModel
from .research_blend import blend_predictions
from .submission import DataPoint, validate_prediction

OUTPUT = EVIDENCE / "P4/runtime"
SPLIT = ROOT / "configs/research_wave2_split.json"
SPLIT_SHA = "20ba61747365f63594498f6a6e015538307a939f29b9ad96892b8f70070703e4"
BASE_IDS = ("P3-R1", "P3-LGB", "P3-GRU-S17", "P3-GRU-S19")
VARIANTS = {f"{base}-S{seed}": (base, seed) for seed in (17, 19) for base in ("LGB", "R1")}
FAST_SYMBOLS = ("LGBM_BoosterPredictForMatSingleRowFastInit", "LGBM_BoosterPredictForMatSingleRowFast", "LGBM_FastConfigFree")
SPEC = {
    "schema": "research_runtime_spec_v1", "stage": "P4", "budget": "open",
    "seq_ix": [531068848, 1048767570, 1386210565, 270413785],
    "selection": "P3 Tune256 positions [0,85,170,255], chosen before raw/errors",
    "steps": 20000, "warmup": 99, "variants": {k: list(v) for k, v in VARIANTS.items()},
    "chunks": [0, 1, 98, 99, 100, 255, 256, 257, 1024, 4096, 8192, 16384, 19999, 20000],
    "alpha": [0.5, 0.5], "formula": "float32 clip(0.5*clip(base)+0.5*clip(gru),-2,2)",
    "exact": ["X0", "X1", "native_gru_output", "native_gru_state", "lgb_float32", "LGB_blend", "reset", "prefix"],
    "tolerances": {"ridge": {"atol": 2e-5, "rtol": 2e-5},
                   "R1_blend": {"atol": 5e-5, "rtol": 0.0},
                   "torch_native": {"atol": 2e-5, "rtol": 2e-4}},
    "benchmark": {"preflight_rows": 256, "preflight_wall_seconds": 10.0,
                  "fast_mean_ms": 1.0, "fast_rows": 2048, "slow_rows": 512, "repeats": 3,
                  "threads": 1, "quantiles": [0.5, 0.95, 0.99], "quantile_method": "linear",
                  "clock": "perf_counter_ns around predict only; validation outside timer"},
    "scope": "local Windows CPU development runtime; no quality, official valid or platform claim",
    "data": "train features and service columns only; no targets; no persistent raw cache",
    "state": "all rows update X1 and native GRU; seq_ix only resets; need_prediction only controls return",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def inside(base, name):
    base = Path(base).resolve()
    path = (base / name).resolve()
    if not path.is_relative_to(base):
        raise ValueError("path leaves its owned root")
    return path


def owned_output(path):
    result = Path(path).resolve()
    if not result.is_relative_to(OUTPUT.resolve()):
        raise ValueError("runtime outputs must stay within P4/runtime")
    return result


def code_paths():
    # Deliberately excludes research_neural.py and the concurrent ablation code.
    names = ["research_runtime.py", "research.py", "research_gru.py", "research_lgb.py",
             "research_ridge.py", "research_blend.py", "submission.py", "data.py",
             "features.py", "paths.py", "metric.py", "native_gru.cpp", "__init__.py"]
    return [ROOT / "src/alpha_connectome" / name for name in names] + [
        ROOT / "scripts/research_runtime.py", ROOT / "tests/test_research_runtime.py",
        ROOT / "scripts/build_research_gru.py"]


def native_inventory():
    available = {name: hasattr(lgb.basic._LIB, name) for name in FAST_SYMBOLS}
    if not all(available.values()):
        raise RuntimeError("installed LightGBM lacks the frozen fast-row ABI")
    return {"symbols": available, "binding": _native_runtime_binding(lgb)}


def _checked(mapping, base=ROOT):
    for name, digest in mapping.items():
        if file_hash(inside(base, name)) != digest:
            raise ValueError(f"SHA mismatch: {name}")


def historical_binding():
    """Read/hash existing metadata and weights only; never open the dataset."""
    if (EVIDENCE / "P4/confirm_open.json").exists():
        raise PermissionError("P4 Confirm is already open")
    if file_hash(SPLIT) != SPLIT_SHA:
        raise ValueError("coordinator's wave2 split SHA changed")
    split, stage = read(SPLIT), EVIDENCE / "P3"
    if split["status"] != "frozen" or split["confirm_open"] is not False:
        raise PermissionError("new Confirm must remain closed")
    protocol, ready = read(stage / "protocol.json"), read(stage / "ready.json")
    if protocol["status"] != "frozen" or ready["protocol_sha256"] != file_hash(stage / "protocol.json"):
        raise ValueError("P3 preprocessing binding changed")
    if versions() != protocol["versions"]:
        raise ValueError("runtime versions differ from the frozen P3 environment")
    if [protocol["memberships"]["tune"][i] for i in (0, 85, 170, 255)] != SPEC["seq_ix"]:
        raise ValueError("P3 development sequence order changed")
    if set(SPEC["seq_ix"]) & (set(protocol["memberships"]["confirm"]) | set(split["memberships"]["confirm"])):
        raise ValueError("runtime may not consume Confirm")
    index = read(EVIDENCE / "source_index.json")
    if canonical_hash(index["census"]) != protocol["source"]["observed"]["census_sha256"]:
        raise ValueError("source census changed")
    paths = [SPLIT, EVIDENCE / "source_index.json", stage / "protocol.json", stage / "ready.json",
             ROOT / "configs/paths.local.toml", DEFAULT_LIBRARY, DEFAULT_LIBRARY.with_suffix(".build.json")]
    for representation in ("X0", "X1"):
        path = stage / f"scaler_{representation}.npz"
        if file_hash(path) != ready["scaler_sha256"][representation]:
            raise ValueError("P3 scaler changed")
        paths.append(path)
    current = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in code_paths()}
    selections = {}
    for key in BASE_IDS:
        path = stage / "selections" / f"{key}.json"
        value = read(path)
        if value["recipe_id"] != key or value["selection_role"] != "tune":
            raise ValueError("wrong selected model")
        _checked(value["artifacts"], EVIDENCE)
        _checked({value["checkpoint"]["path"]: value["checkpoint"]["sha256"]})
        # Check inference dependencies, not concurrent trainer implementation.
        for name, digest in value["entry"]["code_sha256"].items():
            if name in current and current[name] != digest:
                raise ValueError(f"historical inference source changed: {name}")
        if key.startswith("P3-GRU") and value["choice"]["epoch"] != 3:
            raise ValueError("GRU checkpoint differs from the accepted recipe")
        paths.extend([path, *[inside(EVIDENCE, name) for name in value["artifacts"]]])
        selections[key] = value
    manifest = read(inside(EVIDENCE, selections["P3-LGB"]["model_dir"]) / "lgb_model.json")
    if [v["best_iteration"] for v in manifest["targets"]] != [299, 296]:
        raise ValueError("LightGBM selected tree counts changed")
    native = native_inventory()
    if manifest["native_runtime"] != native["binding"]:
        raise ValueError("LightGBM runtime differs from P3")
    metadata = read(DEFAULT_LIBRARY.with_suffix(".build.json"))
    if (metadata["library_sha256"] != file_hash(DEFAULT_LIBRARY)
            or metadata["source_sha256"] != current["src/alpha_connectome/native_gru.cpp"]
            or metadata["builder_sha256"] != current["scripts/build_research_gru.py"]):
        raise ValueError("native GRU build binding changed")
    for key in ("P3-GRU-S17", "P3-GRU-S19"):
        if selections[key]["choice"]["predictor_provenance"]["build"]["library_sha256"] != metadata["library_sha256"]:
            raise ValueError("selected GRU used a different native build")
    return {"code_sha256": current,
            "artifact_sha256": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(set(paths))},
            "selections": selections, "native": native, "versions": versions(),
            "source": protocol["source"]["observed"],
            "raw_array_sha256": {str(i): {k: ready["source_array_hashes"][str(i)][k] for k in ("x", "mask")} for i in SPEC["seq_ix"]}}


def freeze(output=OUTPUT):
    output = owned_output(output)
    if (output / "protocol.json").exists():
        raise FileExistsError("runtime protocol already frozen")
    binding = historical_binding()
    protocol = {"schema": "research_runtime_protocol_v1", "status": "frozen",
                "run_permission": False, "review_required": True,
                "output_root": output.relative_to(ROOT).as_posix(),
                "spec": SPEC, "spec_sha256": canonical_hash(SPEC),
                "created_utc": utc_now(), **binding}
    write_json(output / "protocol.json", protocol, exclusive=True)
    return {"protocol": str(output / "protocol.json"), "protocol_sha256": file_hash(output / "protocol.json"),
            "spec_sha256": protocol["spec_sha256"], "raw_read": False, "run_permission": False}


def validate_review(protocol, digest, review):
    """The reviewer must be externally supplied; the implementation never writes it."""
    if (review.get("schema") != "research_runtime_review_v1"
            or review.get("verdict") not in ("PASS", "PASS_WITH_RISKS")
            or review.get("independent") is not True or review.get("run_permission") is not True
            or not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip()
            or review.get("protocol_sha256") != digest
            or review.get("spec_sha256") != protocol["spec_sha256"]
            or review.get("code_sha256") != protocol["code_sha256"]
            or review.get("artifact_sha256") != protocol["artifact_sha256"]
            or review.get("scope") != "P4 runtime real development parity and benchmark"
            or review.get("checks") != {"synthetic_tests": True, "causality": True, "provenance": True,
                                        "confirm_closed": True, "no_trainer_dependency": True}):
        raise PermissionError("a matching independent runtime review is required")


def admit(protocol_path, review_path):
    protocol_path = Path(protocol_path).resolve()
    output = owned_output(protocol_path.parent)
    if protocol_path.name != "protocol.json":
        raise ValueError("expected frozen protocol.json")
    if not Path(review_path).resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("review must remain in this repository")
    protocol, review = read(protocol_path), read(review_path)
    if (protocol.get("schema") != "research_runtime_protocol_v1" or protocol.get("status") != "frozen"
            or protocol.get("run_permission") is not False or protocol.get("review_required") is not True
            or protocol.get("output_root") != output.relative_to(ROOT).as_posix()
            or protocol.get("spec") != SPEC or protocol.get("spec_sha256") != canonical_hash(SPEC)):
        raise ValueError("runtime protocol differs from the implementation")
    validate_review(protocol, file_hash(protocol_path), review)
    actual = historical_binding()
    for key in actual:
        if actual[key] != protocol[key]:
            raise ValueError(f"runtime binding changed: {key}")
    return protocol, output


class CausalFeatures:
    """Keep scipy lfilter delay state (beta*EMA), including exact row-zero init."""
    def __init__(self, scalers):
        self.scalers = {}
        for name, width in (("X0", 112), ("X1", 448)):
            mean, scale = (np.asarray(v) for v in scalers[name])
            if (mean.shape != (width,) or scale.shape != (width,) or mean.dtype != np.float32
                    or scale.dtype != np.float32 or not np.isfinite(mean).all()
                    or not np.isfinite(scale).all() or np.any(scale <= 0)):
                raise ValueError("invalid frozen float32 scaler")
            self.scalers[name] = (mean.copy(), scale.copy())
        self.reset()

    def reset(self):
        self.previous = None
        self.delays = [None, None]

    @staticmethod
    def checked(raw):
        raw = np.asarray(raw)
        if raw.ndim != 2 or raw.shape[1] != 112 or raw.dtype != np.float32 or not np.isfinite(raw).all():
            raise ValueError("raw features must be finite float32 [steps,112]")
        return raw

    def _scaled(self, raw, expanded):
        return tuple((values - self.scalers[name][0]) / self.scalers[name][1]
                     for name, values in (("X0", raw), ("X1", expanded)))

    def forward_chunk(self, raw):
        raw = self.checked(raw)
        result = np.empty((len(raw), 448), np.float32)
        if not len(raw):
            return self._scaled(raw, result)
        first = self.previous is None
        result[:, :112] = raw
        result[0, 112:224] = 0 if first else raw[0] - self.previous
        result[1:, 112:224] = raw[1:] - raw[:-1]
        for k, period in enumerate((16, 128)):
            alpha = np.float32(2 / (period + 1))
            beta = np.float32(1) - alpha
            start = int(first)
            if first:
                result[0, 224 + k * 112:336 + k * 112] = raw[0]
                self.delays[k] = beta * raw[0]
            if len(raw) > start:
                ema, delay = lfilter(np.array([alpha], np.float32), np.array([1, -beta], np.float32),
                                     raw[start:], axis=0, zi=self.delays[k][None])
                result[start:, 224 + k * 112:336 + k * 112] = ema
                self.delays[k] = delay[0].copy()
        self.previous = raw[-1].copy()
        return self._scaled(raw, result)

    def forward_row(self, raw):
        row = self.checked(np.asarray(raw)[None])[0]
        result = np.empty(448, np.float32)
        result[:112] = row
        result[112:224] = 0 if self.previous is None else row - self.previous
        for k, period in enumerate((16, 128)):
            alpha = np.float32(2 / (period + 1))
            beta = np.float32(1) - alpha
            ema = row if self.previous is None else alpha * row + self.delays[k]
            result[224 + k * 112:336 + k * 112] = ema
            self.delays[k] = beta * ema
        self.previous = row.copy()
        return self._scaled(row, result)


class FastLGB:
    """Thin ABI adapter over the same immutable boosters, with owned FastConfigs."""
    def __init__(self, model):
        self.model, self.handles, self.closed = model, [], False
        lib = self.lib = lgb.basic._LIB
        lib.LGBM_BoosterPredictForMatSingleRowFastInit.argtypes = [ctypes.c_void_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int32, ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p)]
        lib.LGBM_BoosterPredictForMatSingleRowFastInit.restype = ctypes.c_int
        lib.LGBM_BoosterPredictForMatSingleRowFast.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double)]
        lib.LGBM_BoosterPredictForMatSingleRowFast.restype = ctypes.c_int
        lib.LGBM_FastConfigFree.argtypes = [ctypes.c_void_p]
        lib.LGBM_FastConfigFree.restype = ctypes.c_int
        self.buffer = np.empty(2, np.float64)
        self.length = ctypes.c_int64()
        self.reinitialize()

    def check(self, status):
        lgb.basic._safe_call(status)

    def reinitialize(self):
        for handle in self.handles:
            self.check(self.lib.LGBM_FastConfigFree(handle))
        self.handles = []
        try:
            for booster, iteration in zip(self.model.boosters, self.model.best_iterations):
                handle = ctypes.c_void_p()
                self.check(self.lib.LGBM_BoosterPredictForMatSingleRowFastInit(
                    booster._handle, 0, 0, iteration, 0, self.model.feature_count,
                    b"num_threads=1 pred_early_stop=false", ctypes.byref(handle)))
                self.handles.append(handle)
        except BaseException:
            self.close()
            raise

    def predict_sequence(self, x):
        if self.closed:
            raise RuntimeError("closed fast predictor")
        try:
            return self.model.predict_sequence(x)
        finally:
            # Frozen batch predictor uses eight threads; FastInit must restore one.
            self.reinitialize()

    def predict_row(self, x):
        if self.closed:
            raise RuntimeError("closed fast predictor")
        x = np.asarray(x)
        if x.dtype != np.float32 or x.shape != (self.model.feature_count,) or not np.isfinite(x).all():
            raise ValueError("fast LGB expects one finite float32 row")
        x = np.ascontiguousarray(x)
        for k, handle in enumerate(self.handles):
            self.check(self.lib.LGBM_BoosterPredictForMatSingleRowFast(handle, x.ctypes.data,
                ctypes.byref(self.length), self.buffer[k:k + 1].ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
            if self.length.value != 1:
                raise ValueError("native LGB returned the wrong length")
        result = self.buffer.astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite native LGB output")
        return result

    def close(self):
        for handle in self.handles:
            self.check(self.lib.LGBM_FastConfigFree(handle))
        self.handles = []
        self.closed = True


class RowRidge:
    def __init__(self, model):
        self.model = model

    def predict_sequence(self, x):
        return self.model.predict_sequence(x)

    def predict_row(self, x):
        return self.model.predict_sequence(x[None])[0]

    def close(self):
        pass


class Pipeline:
    def __init__(self, scalers, base, gru):
        self.features, self.base, self.gru = CausalFeatures(scalers), base, gru
        self.reset()

    def reset(self):
        self.features.reset()
        self.state, self.last = None, None

    def forward_chunk(self, raw):
        x0, x1 = self.features.forward_chunk(raw)
        base = self.base.predict_sequence(x1)
        gru, self.state = self.gru.forward_chunk(x0, self.state)
        result = blend_predictions(base, gru, SPEC["alpha"])
        self.last = {"X0": x0, "X1": x1, "base": base, "gru": gru, "blend": result}
        return result

    def forward_row(self, raw):
        x0, x1 = self.features.forward_row(raw)
        base = self.base.predict_row(x1)
        gru, self.state = self.gru.forward_chunk(x0[None], self.state)
        result = blend_predictions(base[None], gru, SPEC["alpha"])[0]
        self.last = {"X0": x0, "X1": x1, "base": base, "gru": gru[0], "blend": result}
        return result

    def close(self):
        self.base.close()
        self.gru.close()


class Callback:
    def __init__(self, pipeline):
        self.pipeline, self.seq_ix, self.next_step = pipeline, None, 0

    def predict(self, point):
        if point.seq_ix != self.seq_ix:
            if point.step_in_seq != 0:
                raise ValueError("a new sequence must begin at zero")
            self.pipeline.reset()
            self.seq_ix, self.next_step = point.seq_ix, 0
        if point.step_in_seq != self.next_step:
            raise ValueError("sequence rows must be contiguous and ordered")
        value = self.pipeline.forward_row(point.state)
        self.next_step += 1
        return value if point.need_prediction else None


def load_pipeline(protocol, variant):
    base, seed = VARIANTS[variant]
    scalers = {}
    for name in ("X0", "X1"):
        with np.load(EVIDENCE / "P3" / f"scaler_{name}.npz", allow_pickle=False) as data:
            scalers[name] = (data["mean"].copy(), data["scale"].copy())
    selected = protocol["selections"]
    base_dir = inside(EVIDENCE, selected[f"P3-{base}"]["model_dir"])
    if base == "LGB":
        adapter = FastLGB(load_lgb(base_dir))
    else:
        with np.load(base_dir / "weights.npz", allow_pickle=False) as data:
            adapter = RowRidge(RidgeModel("X1", data["coefficients"].copy(), data["intercept"].copy()))
    try:
        selection = selected[f"P3-GRU-S{seed}"]
        checkpoint = torch.load(inside(ROOT, selection["checkpoint"]["path"]), map_location="cpu", weights_only=True)
        model = build_model(seed=seed)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        expected = selection["choice"]["predictor_provenance"]["parameter_sha256"]
        if hashlib.sha256(_parameters(model).tobytes()).hexdigest() != expected:
            raise ValueError("GRU packed parameters differ from selected native snapshot")
        return Pipeline(scalers, adapter, NativeGRUPredictor(model)), model
    except BaseException:
        adapter.close()
        raise


def npy_hash(array):
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return hashlib.sha256(stream.getvalue()).hexdigest()


class DevelopmentReader:
    """Only admitted P3 Tune IDs; project-local metadata, one train row group."""
    def __init__(self, protocol):
        from .paths import load_data_paths
        from .data import footer_sha256, validate_schema
        import pyarrow.parquet as pq
        self.protocol = protocol
        self.path = load_data_paths().train
        expected = protocol["source"]
        if self.path.stat().st_size != expected["bytes"] or footer_sha256(self.path) != expected["footer_sha256"]:
            raise ValueError("train source fingerprint changed")
        self.parquet = pq.ParquetFile(self.path)
        validate_schema(self.parquet.schema_arrow, "train")
        self.index = dict(read(EVIDENCE / "source_index.json")["census"])

    def get(self, seq_ix):
        from .features import FEATURE_NAMES
        if seq_ix not in SPEC["seq_ix"]:
            raise PermissionError("sequence outside frozen development runtime set")
        table = self.parquet.read_row_group(self.index[seq_ix],
            columns=["seq_ix", "step_in_seq", "need_prediction", *FEATURE_NAMES], use_threads=False)
        steps = table["step_in_seq"].to_numpy()
        mask = table["need_prediction"].to_numpy()
        if (len(table) != 20000 or not np.all(table["seq_ix"].to_numpy() == seq_ix)
                or not np.array_equal(steps, np.arange(20000)) or mask.dtype != np.bool_
                or not np.array_equal(mask, steps >= 99)):
            raise ValueError("invalid whole development sequence")
        raw = np.column_stack([table[name].to_numpy() for name in FEATURE_NAMES]).astype(np.float32)
        if not np.isfinite(raw).all():
            raise ValueError("nonfinite source")
        expected = self.protocol["raw_array_sha256"][str(seq_ix)]
        if npy_hash(raw) != expected["x"] or npy_hash(mask) != expected["mask"]:
            raise ValueError("restored features/mask differ from original P3 arrays")
        return raw

    def close(self):
        self.parquet.close()


class ParityFailure(AssertionError):
    def __init__(self, details):
        self.details = details
        super().__init__(json.dumps(details, allow_nan=False))


def compare_arrays(name, actual, expected, tolerance=None):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ParityFailure({"name": name, "shape_or_dtype_mismatch": True})
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ParityFailure({"name": name, "nonfinite": True})
    delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    if tolerance is None:
        different = actual.view(np.uint8).reshape(-1) != expected.view(np.uint8).reshape(-1)
        passed = not np.any(different)
    else:
        different = delta > tolerance["atol"] + tolerance["rtol"] * np.abs(expected.astype(np.float64))
        passed = not np.any(different)
    result = {"name": name, "passed": bool(passed), "exact": tolerance is None,
              "max_abs": float(delta.max(initial=0)), "rmse": float(np.sqrt(np.mean(delta ** 2))) if delta.size else 0.0,
              "different_bytes" if tolerance is None else "violations": int(np.count_nonzero(different))}
    if not passed:
        result["first_difference_flat"] = int(np.flatnonzero(different)[0])
        raise ParityFailure(result)
    return result


def feature_state(pipeline):
    return [pipeline.state.copy(), pipeline.features.previous.copy(),
            *[v.copy() for v in pipeline.features.delays]]


def compare_state(name, pipeline, expected):
    return [compare_arrays(f"{name}/{k}", a, b) for k, (a, b) in enumerate(zip(feature_state(pipeline), expected))]


def parity_sequence(pipeline, model, raw, seq_ix, base, other_prefix):
    """All 20k rows; trace arrays are small, raw features never persisted."""
    if len(raw) != SPEC["steps"]:
        raise ValueError("parity requires a whole 20000-row sequence")
    original_sha = npy_hash(raw)
    base_tol = SPEC["tolerances"]["ridge"] if base == "R1" else None
    blend_tol = SPEC["tolerances"]["R1_blend"] if base == "R1" else None
    checks = []
    reference = {}
    for name in ("X0", "X1"):
        mean, scale = pipeline.features.scalers[name]
        reference[name] = (expanded_features(raw, name) - mean) / scale
    reference["base"] = pipeline.base.predict_sequence(reference["X1"])
    reference["gru"], final_gru = pipeline.gru.forward_chunk(reference["X0"])
    reference["blend"] = blend_predictions(reference["base"], reference["gru"], SPEC["alpha"])
    with torch.inference_mode():
        torch_out, torch_state = model.forward_chunk(torch.from_numpy(reference["X0"][None]))
    checks.append(compare_arrays("torch_native/output", reference["gru"], torch_out[0].numpy(), SPEC["tolerances"]["torch_native"]))
    checks.append(compare_arrays("torch_native/state", final_gru, torch_state[:, 0].numpy(), SPEC["tolerances"]["torch_native"]))
    del torch_out, torch_state

    pipeline.reset()
    pipeline.forward_chunk(raw)
    for name in reference:
        checks.append(compare_arrays(f"full/{name}", pipeline.last[name], reference[name]))
    checks.append(compare_arrays("full/state", pipeline.state, final_gru))
    full_state = feature_state(pipeline)

    pipeline.reset()
    chunk_predictions, boundaries = [], {}
    for lo, hi in zip(SPEC["chunks"][:-1], SPEC["chunks"][1:]):
        chunk_predictions.append(pipeline.forward_chunk(raw[lo:hi]))
        for name in reference:
            tol = base_tol if name == "base" else blend_tol if name == "blend" else None
            checks.append(compare_arrays(f"chunk/{lo}:{hi}/{name}", pipeline.last[name], reference[name][lo:hi], tol))
        boundaries[hi] = feature_state(pipeline)
    checks.extend(compare_state("chunk/final", pipeline, full_state))
    chunks = np.concatenate(chunk_predictions)

    callback = Callback(pipeline)
    row = {name: np.empty((len(raw), 2), np.float32) for name in ("base", "gru", "blend")}
    for t, values in enumerate(raw):
        output = callback.predict(DataPoint(seq_ix, t, t >= 99, values))
        validate_prediction(output, t >= 99)
        for name in ("X0", "X1"):
            # Fail at the first wrong feature, before any tree error can hide it.
            compare_arrays(f"row/{t}/{name}", pipeline.last[name], reference[name][t])
        for name in row:
            row[name][t] = pipeline.last[name]
        if t + 1 in boundaries:
            checks.extend(compare_state(f"row/boundary/{t + 1}", pipeline, boundaries[t + 1]))
    for name in row:
        tol = base_tol if name == "base" else blend_tol if name == "blend" else None
        checks.append(compare_arrays(f"row/{name}", row[name], reference[name], tol))

    # Same callback survives A -> B -> A; altered IDs and output masks cannot
    # alter model inputs/state. B is another admitted real development prefix.
    callback.predict(DataPoint(seq_ix + 10_000_000_000, 0, False, other_prefix[0]))
    for t, values in enumerate(other_prefix[1:], 1):
        callback.predict(DataPoint(seq_ix + 10_000_000_000, t, t >= 99, values))
    for label, key, masked in (("reset", seq_ix, False), ("renamed_masked", seq_ix + 20_000_000_000, True)):
        replay = []
        for t, values in enumerate(raw[:257]):
            needed = t >= 99 and not (masked and t % 17 == 0)
            output = callback.predict(DataPoint(key, t, needed, values))
            validate_prediction(output, needed)
            replay.append(pipeline.last["blend"].copy())
        checks.append(compare_arrays(label, np.asarray(replay), row["blend"][:257]))
        checks.extend(compare_state(f"{label}/state", pipeline, boundaries[257]))

    for cut in (99, 256, 1024):
        pipeline.reset()
        prefix = pipeline.forward_chunk(raw[:cut])
        checks.append(compare_arrays(f"prefix/{cut}", prefix, reference["blend"][:cut], blend_tol))
    altered = raw.copy()
    altered[256:] = altered[256:][::-1]
    pipeline.reset()
    changed = pipeline.forward_chunk(altered)
    checks.append(compare_arrays("future_mutation/prefix", changed[:256], reference["blend"][:256], blend_tol))
    if npy_hash(raw) != original_sha:
        raise AssertionError("inference mutated source features")
    return {"seq_ix": seq_ix, "rows": len(raw), "callbacks": len(raw), "warmup_rows": 99,
            "checks": checks, "input_sha256": original_sha,
            "full_row_chunk_complete": True}, {
                "reference": reference["blend"], "row": row["blend"], "chunk": chunks,
                "raw_base_reference": reference["base"], "raw_base_row": row["base"],
                "raw_gru_reference": reference["gru"], "raw_gru_row": row["gru"], "final_gru": final_gru}


def memory_snapshot():
    """Current/peak process working set and commit; no trainer dependency."""
    if os.name != "nt":
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"peak_rss_bytes": int(rss if platform.system() == "Darwin" else rss * 1024)}
    class Process(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong),
                    *[(name, ctypes.c_size_t) for name in ("peak_rss", "rss", "peak_paged", "paged",
                       "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile", "private")]]
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                    *[(name, ctypes.c_ulonglong) for name in ("total", "available", "total_page",
                       "available_page", "total_virtual", "available_virtual", "extended")]]
    process, memory = Process(), Memory()
    process.cb, memory.length = ctypes.sizeof(process), ctypes.sizeof(memory)
    if (not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(process), process.cb)
            or not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))):
        raise OSError("cannot measure process memory")
    return {"rss_bytes": process.rss, "peak_rss_bytes": process.peak_rss,
            "private_bytes": process.private, "peak_private_commit_bytes": process.peak_pagefile,
            "available_ram_bytes": memory.available, "available_commit_bytes": memory.available_page}


def pin_one_cpu():
    """Own worker only, never changes another process's affinity."""
    torch.set_num_threads(1)
    if os.name == "nt":
        process, system = ctypes.c_size_t(), ctypes.c_size_t()
        kernel = ctypes.windll.kernel32
        kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        if not kernel.GetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.byref(process), ctypes.byref(system)):
            raise OSError("cannot inspect own CPU affinity")
        bit = process.value & -process.value
        if not bit or not kernel.SetProcessAffinityMask(ctypes.c_void_p(-1), bit):
            raise OSError("cannot pin own worker")
        return {"logical_cpu_mask": bit, "prior_mask": process.value, "torch_threads": 1}
    available = os.sched_getaffinity(0)
    cpu = min(available)
    os.sched_setaffinity(0, {cpu})
    return {"logical_cpu": cpu, "torch_threads": 1}


def measured_prefix(pipeline, raw, seq_ix, rows, *, deadline=None, clock=time.perf_counter_ns):
    callback, samples = Callback(pipeline), np.empty(rows, np.int64)
    begin = clock()
    warmup_end = begin
    for t in range(99 + rows):
        point = DataPoint(seq_ix, t, t >= 99, raw[t])
        before = clock()
        value = callback.predict(point)
        after = clock()
        validate_prediction(value, t >= 99)
        if t >= 99:
            samples[t - 99] = after - before
        else:
            warmup_end = after
        if deadline is not None and (after - begin) / 1e9 >= deadline:
            raise TimeoutError(f"runtime preflight exceeded {deadline}s at step {t}")
    return samples, {"warmup_seconds": (warmup_end - begin) / 1e9,
                     "callback_and_contract_seconds": (clock() - begin) / 1e9}


def benchmark_rows(mean_ns):
    if not np.isfinite(mean_ns) or mean_ns < 0:
        raise ValueError("invalid preflight timing")
    settings = SPEC["benchmark"]
    return settings["fast_rows"] if mean_ns <= settings["fast_mean_ms"] * 1e6 else settings["slow_rows"]


def latency_summary(samples):
    values = np.asarray(samples)
    if values.ndim != 1 or not len(values) or np.any(values < 0):
        raise ValueError("latencies must be a nonempty nonnegative vector")
    q = np.quantile(values, SPEC["benchmark"]["quantiles"], method="linear") / 1e6
    return {"count": len(values), "p50_ms": float(q[0]), "p95_ms": float(q[1]), "p99_ms": float(q[2]),
            "max_ms": float(values.max() / 1e6), "mean_ms": float(values.mean() / 1e6)}
