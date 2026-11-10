"""P1/P2/P3 LGB: two Tune-selected boosters on shared Fit-scaled X1 features.

Only ``fit`` and ``tune`` are read. The caller owns the wave's frozen protocol,
source/scaler provenance, resource preflight and the common Compare barrier.
Feature matrices are streamed to private disk files. P1/P2 map them; P3 reads
bounded Sequence blocks. Files are closed and removed after construction. Both
targets reuse the same binned Fit/Tune datasets; Tune always references Fit's bins.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import hashlib
import json
from numbers import Integral
import os
from pathlib import Path
import platform
import tempfile
import time
import tomllib
from typing import Any

import numpy as np

from .metric import GlobalWeightedPearson


RECIPE_ID = "W1-LGB"
RECIPE_STAGES = {"W1-LGB": "P1", "P2-LGB": "P2", "P3-LGB": "P3"}
REPRESENTATION = "X1"
P3_DATASET_BACKEND = "sequence_float32_blocks_v1"
P3_SEQUENCE_BATCH_ROWS = 65_536
ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "pilot_wave1.toml"
_PARAMETER_NAMES = (
    "boosting_type", "objective", "learning_rate", "num_leaves", "max_depth",
    "min_data_in_leaf", "min_sum_hessian_in_leaf", "min_gain_to_split",
    "lambda_l1", "lambda_l2", "max_bin", "bin_construct_sample_cnt",
    "feature_fraction", "bagging_fraction", "bagging_freq", "boost_from_average",
    "linear_tree", "extra_trees", "feature_pre_filter", "zero_as_missing",
    "use_missing", "device_type", "num_threads", "deterministic",
    "force_col_wise", "seed", "data_random_seed", "feature_fraction_seed",
    "bagging_seed",
)
_OWNED_OUTPUTS = (
    "lgb_fit.json", "lgb_model.json", "lgb_t0.txt", "lgb_t1.txt",
    "lgb_t0_history.json", "lgb_t1_history.json",
)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, value: Any) -> None:
    # An interrupted/failed attempt must remain visible; never overwrite it.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _native_runtime_binding(lgb) -> dict:
    """Reject the old MSVC DLL bundled with PyArrow before any native operation.

    In this locked Windows environment, importing PyArrow 18.1 first loads its
    MSVCP140 14.28. LightGBM 4.7 then crashes even on a 32-row Dataset. Importing
    LightGBM first selects the installed System32 runtime and succeeds on the
    identical full Fit. Never unload or replace an already loaded CRT in-process.
    """
    binding = {}
    if os.name == "nt":
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
        kernel.GetModuleHandleW.restype = ctypes.c_void_p
        kernel.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_ulong]
        kernel.GetSystemDirectoryW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint]
        handle = kernel.GetModuleHandleW("MSVCP140.dll")
        loaded, system = ctypes.create_unicode_buffer(32_768), ctypes.create_unicode_buffer(32_768)
        if not handle or not kernel.GetModuleFileNameW(handle, loaded, len(loaded)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not kernel.GetSystemDirectoryW(system, len(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        path = Path(loaded.value).resolve()
        expected = (Path(system.value) / "MSVCP140.dll").resolve()
        if path != expected:
            raise RuntimeError(
                f"MSVCP140 runtime is {path}; this recipe requires the installed system runtime. "
                "Start a fresh process and import lightgbm before pyarrow or ResearchStore."
            )
        binding.update(msvcp140_path=str(path), msvcp140_sha256=_sha256(path))
    # Bind the actually loaded binary, not merely the Python package version.
    binary = Path(lgb.basic._LIB._name).resolve()
    binding.update(lightgbm_binary_path=str(binary), lightgbm_binary_sha256=_sha256(binary))
    return binding


def _settings() -> tuple[dict, dict, int]:
    with CONFIG_PATH.open("rb") as stream:
        protocol = tomllib.load(stream)
    recipe = protocol["recipes"][RECIPE_ID]
    if recipe["representation"] != REPRESENTATION or recipe["outputs"] != 2:
        raise ValueError("W1-LGB requires two targets and shared X1 features")
    params = {name: recipe[name] for name in _PARAMETER_NAMES}
    params["metric"] = "None"
    params["verbosity"] = -1
    return recipe, params, protocol["features"][REPRESENTATION]["dimension"]


def _validate_p3_execution(execution) -> None:
    if (not isinstance(execution, dict) or type(execution.get("num_threads")) is not int
            or execution["num_threads"] != 8):
        raise ValueError("P3-LGB execution.num_threads must be the frozen integer 8")
    if execution.get("dataset_backend") != P3_DATASET_BACKEND:
        raise ValueError(f"P3-LGB execution.dataset_backend must be {P3_DATASET_BACKEND}")
    if (type(execution.get("sequence_batch_rows")) is not int
            or execution["sequence_batch_rows"] != P3_SEQUENCE_BATCH_ROWS):
        raise ValueError("P3-LGB execution.sequence_batch_rows must be the frozen integer 65536")


def _stage_binding(store, recipe_id: str, fit_ids: list[int], tune_ids: list[int], width: int) -> dict:
    """Validate follow-up evidence before reading data or constructing bins.

    The coordinator separately validates the concrete recipes[recipe_id] entry
    and attempt/code binding. P3 binds its thread count and bounded Dataset reader.
    """
    expected_stage = RECIPE_STAGES.get(recipe_id)
    stage = getattr(store, "stage", "P1")
    if expected_stage is None or stage != expected_stage:
        raise ValueError(f"recipe/stage mismatch: {recipe_id} / {stage}")
    if stage == "P1":
        binding = {
            "source_recipe_sha256": _sha256(CONFIG_PATH),
            "source_manifest_sha256": _sha256(ROOT / "configs/pilot_wave1_split.json"),
        }
        if hasattr(store, "root"):
            binding["protocol_sha256"] = _sha256(Path(store.root) / "protocol.json")
        return binding

    root = Path(store.root).resolve()
    if root != (ROOT / "artifacts/runs/research_20261101" / stage).resolve():
        raise ValueError(f"{recipe_id} requires the actual {stage} stage root")
    if any((root / f"{role}_open.json").exists() for role in ("meta", "compare", "confirm")):
        raise PermissionError(f"{stage} base fit closed after a downstream barrier opened")
    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))
    protocol, split, recipes, ready = [read(name) for name in
                                      ("protocol.json", "split.json", "recipes.json", "ready.json")]
    recipe_protocol = recipes["protocol"]
    for name, document in (("protocol", protocol), ("split", split), ("recipes", recipe_protocol)):
        if document.get("status") != "frozen" or document.get("run_permission") is not True:
            raise ValueError(f"{stage} {name} is not frozen/authorized")
    if protocol.get("id") != f"research_20261101/{stage}" or recipe_protocol.get("stage") != stage:
        raise ValueError(f"{stage} stage identity differs from its protocol")
    if recipe_id not in recipes["recipes"]:
        raise ValueError(f"{stage} recipe ID is absent from the frozen recipes")
    if protocol != store.protocol:
        raise ValueError("store protocol differs from the frozen stage protocol")
    if ready.get("status") != "ready" or ready.get("stage") != stage:
        raise ValueError(f"{stage} preprocessing is not ready")
    if (ROOT / recipe_protocol["split_manifest"]).resolve() != root / "split.json":
        raise ValueError(f"{stage} recipes name a different split manifest")
    members = protocol["memberships"]
    if members.get("fit") != fit_ids or members.get("tune") != tune_ids or split["memberships"] != members:
        raise ValueError(f"Fit/Tune memberships or order disagree with frozen {stage} split")
    flat = [seq_ix for ids in members.values() for seq_ix in ids]
    if any(not ids for ids in members.values()) or len(set(flat)) != len(flat):
        raise ValueError(f"{stage} memberships must be disjoint nonempty sequence lists")
    membership_sha = hashlib.sha256(json.dumps(
        members, sort_keys=True, ensure_ascii=True, separators=(",", ":"),
    ).encode()).hexdigest()
    if any(document.get("membership_sha256") != membership_sha for document in (protocol, split)):
        raise ValueError(f"{stage} membership SHA mismatch")
    binding = {
        "stage_root": str(root), "protocol_sha256": _sha256(root / "protocol.json"),
        "source_recipe_sha256": _sha256(root / "recipes.json"),
        "source_manifest_sha256": _sha256(root / "split.json"),
        "ready_sha256": _sha256(root / "ready.json"), "membership_sha256": membership_sha,
        "scaler_sha256": {"X1": _sha256(root / "scaler_X1.npz")},
        "weight_mean_sha256": _sha256(root / "weight_mean.npy"),
    }
    for key in ("source_recipe_sha256", "source_manifest_sha256"):
        if protocol.get(key) != binding[key]:
            raise ValueError(f"{stage} {key} mismatch")
    for key in ("protocol_sha256", "weight_mean_sha256"):
        if ready.get(key) != binding[key]:
            raise ValueError(f"{stage} ready {key} mismatch")
    if ready["scaler_sha256"].get("X1") != binding["scaler_sha256"]["X1"]:
        raise ValueError(f"{stage} scaler SHA mismatch")
    actual_scaler = store.scalers["X1"]
    if len(actual_scaler) != 2:
        raise ValueError(f"{stage} in-memory scaler must contain mean and scale")
    with np.load(root / "scaler_X1.npz", allow_pickle=False) as scaler:
        for name, actual in zip(("mean", "scale"), actual_scaler):
            saved, actual = scaler[name], np.asarray(actual)
            if (saved.dtype != np.float32 or saved.shape != (width,)
                    or not np.isfinite(saved).all() or (name == "scale" and np.any(saved <= 0))
                    or actual.dtype != np.float32 or not np.array_equal(actual, saved)):
                raise ValueError(f"{stage} in-memory scaler {name} differs from frozen evidence")
    saved_mean = np.load(root / "weight_mean.npy", allow_pickle=False)
    actual_mean = np.asarray(store.weight_mean)
    if (saved_mean.dtype != np.float32 or actual_mean.dtype != np.float32
            or not np.array_equal(saved_mean, actual_mean)):
        raise ValueError(f"{stage} in-memory Fit weight mean differs from frozen evidence")
    if stage == "P3":
        decision_path = root.parent / "P2/decision.json"
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        decision_sha = _sha256(decision_path)
        plan = decision.get("p3_plan")
        if (decision.get("status") != "frozen" or not isinstance(plan, dict)
                or not isinstance(plan.get("families"), list)
                or "lgb" not in plan.get("families", [])):
            raise ValueError("P3-LGB requires a frozen P2 decision that includes lgb")
        if any(document.get("p2_decision_sha256") != decision_sha
               for document in (protocol, recipe_protocol)):
            raise ValueError("P3 P2 decision SHA mismatch")
        if any(document.get("p3_plan") != plan for document in (protocol, recipe_protocol)):
            raise ValueError("P3 plan differs from the frozen P2 decision")
        entry = recipes["recipes"][recipe_id]
        execution = entry.get("execution", {})
        _validate_p3_execution(execution)
        plan_execution = plan.get("execution")
        if not isinstance(plan_execution, dict) or execution != plan_execution.get("lgb"):
            raise ValueError("P3-LGB execution differs from the frozen P2 decision")
        if (entry.get("family") != "lgb" or entry.get("seed") != 17
                or entry.get("representation") != REPRESENTATION
                or entry.get("original_recipe") != _settings()[0]):
            raise ValueError("P3-LGB scientific recipe differs from W1-LGB")
        binding.update(p2_decision_sha256=decision_sha, execution=execution)
    return binding


class _GlobalWP:
    """Use the canonical centered-moment scorer for one complete Tune target.

    Duplicate the target only within bounded chunks to reuse the two-target
    scorer exactly. Dataset weights are deliberately ignored here: scoring
    weights are abs(clipped target), not an independently estimated Tune mean.
    """

    def __call__(self, predictions, dataset) -> tuple[str, float, bool]:
        labels = np.asarray(dataset.get_label(), dtype=np.float32)
        predictions = np.asarray(predictions, dtype=np.float32)
        if labels.ndim != 1 or predictions.shape != labels.shape:
            raise ValueError("global WP expects one prediction per Tune row")
        metric = GlobalWeightedPearson()
        for start in range(0, len(labels), 65_536):
            y = labels[start:start + 65_536]
            p = predictions[start:start + 65_536]
            metric.update(
                np.column_stack((y, y)), np.column_stack((p, p)),
                np.ones(len(y), dtype=bool),
            )
        result = metric.result()
        if result["undefined_targets"]:
            raise ValueError("undefined Tune global WP; do not rank this recipe")
        return "global_clipped_wp", result["wp_t0"], True


@dataclass
class _Rows:
    path: Path
    targets: np.ndarray
    sequence_rows: list[dict]
    data_sha256: str
    feature_count: int


def _materialize(store, role: str, ids: list[int], scratch: Path, width: int,
                 *, representation: str = REPRESENTATION) -> _Rows:
    """Read whole sequences in manifest order; store only scored training rows."""
    path = scratch / f"{role}.x.float32"
    targets = []
    seen = []
    sequence_rows = []
    digest = hashlib.sha256()
    with path.open("xb") as stream:
        for seq_ix, x, y, mask in store.iter_sequences(role, representation):
            position = len(seen)
            if position >= len(ids) or seq_ix != ids[position]:
                raise ValueError(f"{role} sequence order differs from memberships")
            seen.append(int(seq_ix))
            x, y, mask = np.asarray(x), np.asarray(y), np.asarray(mask)
            if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != width:
                raise ValueError(f"{role} {representation} must be float32 with {width} columns")
            if y.dtype != np.float32 or y.shape != (len(x), 2):
                raise ValueError("targets must be float32 [rows, 2]")
            if mask.dtype != np.bool_ or mask.shape != (len(x),):
                raise ValueError("scoring mask must be bool [rows]")
            if not np.isfinite(x).all() or not np.isfinite(y[mask]).all():
                raise ValueError("nonfinite features or scored targets")
            # The shared reader constructed the representation from ALL rows.
            selected_x = np.ascontiguousarray(x[mask], dtype=np.float32)
            selected_y = np.ascontiguousarray(np.clip(y[mask], -2, 2))
            stream.write(memoryview(selected_x))
            targets.append(selected_y)
            entry = {"seq_ix": int(seq_ix), "rows": len(x), "scored_rows": int(mask.sum())}
            sequence_rows.append(entry)
            digest.update(json.dumps(entry, sort_keys=True).encode("utf-8"))
            for array in (x, y, mask):
                digest.update(memoryview(np.ascontiguousarray(array)))
    if seen != ids:
        raise ValueError(f"{role} did not yield all declared sequences")
    labels = np.concatenate(targets, axis=0)
    if not len(labels):
        raise ValueError(f"{role} has no scored rows")
    return _Rows(path, labels, sequence_rows, digest.hexdigest(), width)


class _Float32FileRows:
    """One owned descriptor; no mapping or unbounded range read.

    LightGBM's Sequence sampler requires float64 rows. Upcasting source float32
    exactly matches its dense C++ loader; the streaming push stays float32.
    Integer and slice access are serial in LightGBM 4.7's Sequence constructor.
    """

    def __init__(self, path: Path, nrows: int, width: int, batch_size: int):
        if any(type(value) is not int or value <= 0 for value in (nrows, width, batch_size)):
            raise ValueError("row count, feature count and batch size must be positive integers")
        self.nrows, self.width, self.batch_size = nrows, width, batch_size
        self._stream = Path(path).open("rb", buffering=0)
        try:
            if os.fstat(self._stream.fileno()).st_size != nrows * width * 4:
                raise ValueError("float32 feature file size differs from declared shape")
        except BaseException:
            self._stream.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._stream.close()

    def __len__(self):
        return self.nrows

    def __getitem__(self, index):
        if self._stream.closed:
            raise ValueError("feature reader is closed")
        single = isinstance(index, Integral) and not isinstance(index, (bool, np.bool_))
        if single:
            start, stop = int(index), int(index) + 1
        elif isinstance(index, slice):
            if index.step is not None and (type(index.step) is not int or index.step != 1):
                raise ValueError("feature reader only supports unit-stride slices")
            start = 0 if index.start is None else index.start
            stop = self.nrows if index.stop is None else index.stop
            if any(not isinstance(i, Integral) or isinstance(i, (bool, np.bool_)) for i in (start, stop)):
                raise TypeError("slice bounds must be integers")
            start, stop = int(start), int(stop)
        else:
            raise TypeError("feature reader accepts an integer or a slice")
        if start < 0 or stop < start or stop > self.nrows:
            raise IndexError("feature reader index outside declared rows")
        if stop - start > self.batch_size:
            raise ValueError("feature read exceeds the frozen batch size")
        # Cast indices to Python int before multiplying: offsets exceed 32 bits in P3.
        self._stream.seek(start * self.width * 4)
        count = (stop - start) * self.width
        values = np.fromfile(self._stream, dtype=np.float32, count=count)
        if values.size != count:
            raise EOFError("feature file ended before the requested rows")
        if single:
            return values.astype(np.float64)
        return values.reshape(stop - start, self.width)


def _dataset(lgb, rows: _Rows, weights: np.ndarray, params: dict, reference=None,
             *, execution=None, sequence_batch_rows=None):
    _native_runtime_binding(lgb)
    if execution is not None:
        if sequence_batch_rows is not None:
            raise ValueError("choose either frozen P3 execution or explicit Sequence blocks")
        _validate_p3_execution(execution)
        if type(params.get("num_threads")) is not int or params["num_threads"] != execution["num_threads"]:
            raise ValueError("P3 Dataset parameters differ from frozen num_threads")
        sequence_batch_rows = execution["sequence_batch_rows"]

    if sequence_batch_rows is not None:
        if type(sequence_batch_rows) is not int or sequence_batch_rows <= 0:
            raise ValueError("Sequence batch rows must be a positive integer")
        if type(params.get("num_threads")) is not int or params["num_threads"] <= 0:
            raise ValueError("Sequence loader requires an explicit positive thread count")
        # Local classes preserve the DLL import order; no import-time LightGBM load.
        class FileSequence(_Float32FileRows, lgb.Sequence):
            pass

        class FullParamsDataset(lgb.Dataset):
            def get_params(self):
                # Upstream Sequence constructs through get_params(), which normally
                # drops num_threads and min_data_in_leaf, unlike the ndarray path.
                return dict(self.params or {})

        with FileSequence(rows.path, len(rows.targets), rows.feature_count,
                          sequence_batch_rows) as sequence:
            dataset = FullParamsDataset(
                sequence, label=np.ascontiguousarray(rows.targets[:, 0]),
                weight=np.ascontiguousarray(weights[:, 0]), reference=reference,
                params=params, free_raw_data=True,
            )
            dataset.construct()
            if dataset.data is not None:
                raise RuntimeError("LightGBM retained raw data after Dataset construction")
        return dataset

    matrix = np.memmap(
        rows.path, dtype=np.float32, mode="r",
        shape=(len(rows.targets), rows.feature_count), order="C",
    )
    try:
        dataset = lgb.Dataset(
            matrix, label=np.ascontiguousarray(rows.targets[:, 0]),
            weight=np.ascontiguousarray(weights[:, 0]), reference=reference,
            params=params, free_raw_data=True,
        )
        dataset.construct()
        if dataset.data is not None:
            raise RuntimeError("LightGBM retained raw data after Dataset construction")
        return dataset
    finally:
        # No consumers of the mapped raw buffer remain after construct().
        matrix._mmap.close()


@dataclass
class LGBModel:
    representation = REPRESENTATION

    boosters: tuple[Any, Any]
    best_iterations: tuple[int, int]
    feature_count: int
    num_threads: int
    recipe_id: str = RECIPE_ID
    stage: str = "P1"

    def predict_sequence(self, x) -> np.ndarray:
        """Predict all scaled rows of this model's representation, including warmup."""
        x = np.asarray(x)
        if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != self.feature_count:
            raise ValueError(f"expected float32 [rows, {self.feature_count}] {self.representation}")
        if not np.isfinite(x).all():
            raise ValueError("nonfinite prediction features")
        if not len(x):
            return np.empty((0, 2), dtype=np.float32)
        predictions = np.column_stack([
            booster.predict(x, num_iteration=iteration, num_threads=self.num_threads)
            for booster, iteration in zip(self.boosters, self.best_iterations)
        ]).astype(np.float32)
        if not np.isfinite(predictions).all():
            raise ValueError("nonfinite LightGBM predictions")
        return predictions


def _fit_boosters(lgb, recipe_id, recipe, params, fit, tune, fit_weights, tune_weights,
                  fit_dataset, tune_dataset, output):
    """Common two-target optimizer/selection loop; caller owns stage gates."""
    boosters, best_iterations, selections = [], [], []
    for target in range(2):
        fit_dataset.set_label(np.ascontiguousarray(fit.targets[:, target]))
        fit_dataset.set_weight(np.ascontiguousarray(fit_weights[:, target]))
        tune_dataset.set_label(np.ascontiguousarray(tune.targets[:, target]))
        tune_dataset.set_weight(np.ascontiguousarray(tune_weights[:, target]))
        history = {}
        target_started = time.monotonic()
        target_cpu_started = time.process_time()
        print(f"{recipe_id} fitting t{target}", flush=True)
        try:
            booster = lgb.train(
                params, fit_dataset, num_boost_round=recipe["num_boost_round"],
                valid_sets=[tune_dataset], valid_names=["tune"], feval=_GlobalWP(),
                callbacks=[
                    lgb.record_evaluation(history), lgb.log_evaluation(period=25),
                    lgb.early_stopping(
                        recipe["early_stopping_rounds"], first_metric_only=True,
                        verbose=False, min_delta=recipe["early_stopping_min_delta"],
                    ),
                ],
            )
        except Exception as error:
            _write_json(output / f"lgb_t{target}_history.json", {
                "target": f"t{target}", "status": "failed", "history": history,
                "error": f"{type(error).__name__}: {error}",
                "fit_wall_seconds": time.monotonic() - target_started,
                "fit_process_cpu_seconds": time.process_time() - target_cpu_started,
            })
            raise
        iteration = int(booster.best_iteration)
        scores = history["tune"]["global_clipped_wp"]
        if iteration != int(np.argmax(scores)) + 1:
            raise RuntimeError("selected iteration is not the earliest maximum Tune WP")
        model_path = output / f"lgb_t{target}.txt"
        booster.save_model(str(model_path), num_iteration=iteration)
        _write_json(output / f"lgb_t{target}_history.json", {
            "target": f"t{target}", "status": "completed", "tune_global_clipped_wp": scores,
            "rounds_evaluated": len(scores), "best_iteration": iteration,
            "best_tune_wp": scores[iteration - 1],
            "fit_wall_seconds": time.monotonic() - target_started,
            "fit_process_cpu_seconds": time.process_time() - target_cpu_started,
        })
        boosters.append(booster)
        best_iterations.append(iteration)
        selections.append({
            "target": f"t{target}", "best_iteration": iteration,
            "best_tune_wp": scores[iteration - 1], "rounds_evaluated": len(scores),
            "model_file": model_path.name, "model_sha256": _sha256(model_path),
            "stored_tree_count": booster.num_trees(),
        })
        print(f"{recipe_id} t{target} selected iteration {iteration}, Tune WP={scores[iteration - 1]:.8f}", flush=True)
    return boosters, best_iterations, selections


def fit_lgb(store, output_dir, recipe_id: str = RECIPE_ID) -> LGBModel:
    """Fit W1-LGB or its scientific-parameter-preserving follow-ups.

    A new attempt needs a fresh output directory (or one containing only the
    coordinator's provenance). Model/history/fit files are never overwritten.
    Fixed: 300 rounds, early stopping 30; P1/P2 use four threads, frozen P3 eight.
    """
    import lightgbm as lgb

    native_runtime = _native_runtime_binding(lgb)
    started = time.monotonic()
    cpu_started = time.process_time()
    recipe, params, width = _settings()
    stage = getattr(store, "stage", "P1")
    if recipe_id not in RECIPE_STAGES or RECIPE_STAGES[recipe_id] != stage:
        raise ValueError(f"recipe/stage mismatch: {recipe_id} / {stage}")
    fit_ids, tune_ids = list(store.ids("fit")), list(store.ids("tune"))
    if not fit_ids or not tune_ids:
        raise ValueError("Fit and Tune memberships must be nonempty")
    if len(set(fit_ids)) != len(fit_ids) or len(set(tune_ids)) != len(tune_ids):
        raise ValueError("duplicate sequence membership")
    if set(fit_ids) & set(tune_ids):
        raise ValueError("Fit and Tune memberships overlap")
    means = np.asarray(store.weight_mean, dtype=np.float32)
    if means.shape != (2,) or not np.isfinite(means).all() or np.any(means <= 0):
        raise ValueError("Fit weight means must be two positive finite numbers")
    stage_binding = _stage_binding(store, recipe_id, fit_ids, tune_ids, width)
    if stage == "P3":
        # A stage execution choice, never an implicit environment/CLI override.
        threads = stage_binding["execution"]["num_threads"]
        recipe = {**recipe, "num_threads": threads}
        params = {**params, "num_threads": threads}
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in _OWNED_OUTPUTS):
        raise FileExistsError("preserve existing LGB attempt; use a fresh output directory")
    scratch = Path(tempfile.mkdtemp(prefix=".lgb-scratch-", dir=output)).resolve()
    datasets = []
    try:
        fit = _materialize(store, "fit", fit_ids, scratch, width)
        tune = _materialize(store, "tune", tune_ids, scratch, width)
        measured_means = np.abs(fit.targets).mean(axis=0, dtype=np.float64).astype(np.float32)
        if not np.allclose(means, measured_means, rtol=2e-6, atol=1e-8):
            raise ValueError("store.weight_mean disagrees with scored Fit targets")
        fit_weights = np.abs(fit.targets) / means
        tune_weights = np.abs(tune.targets) / means
        if stage in ("P2", "P3") and stage_binding != _stage_binding(store, recipe_id, fit_ids, tune_ids, width):
            raise ValueError(f"{stage} binding changed during materialization")
        _write_json(output / "lgb_fit.json", {
            "recipe_id": recipe_id, "stage": stage, "recipe": recipe,
            "parameter_recipe_id": RECIPE_ID, "stage_binding": stage_binding,
            "source_recipe_sha256": stage_binding["source_recipe_sha256"],
            "source_manifest_sha256": stage_binding["source_manifest_sha256"],
            "protocol_sha256": stage_binding.get("protocol_sha256"),
            "lightgbm_parameters": params, "feature_count": width,
            "fit_weight_mean": means.tolist(), "fit_seq_ix": fit_ids, "tune_seq_ix": tune_ids,
            "fit_sequences": fit.sequence_rows, "tune_sequences": tune.sequence_rows,
            "fit_scaled_data_sha256": fit.data_sha256,
            "tune_scaled_data_sha256": tune.data_sha256,
            "config_sha256": stage_binding["source_recipe_sha256"],
            "parameter_config_sha256": _sha256(CONFIG_PATH),
            "source_sha256": _sha256(Path(__file__)),
            "scorer_sha256": _sha256(Path(__file__).with_name("metric.py")),
            "split_manifest_sha256": stage_binding["source_manifest_sha256"],
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "lightgbm": lgb.__version__},
            "native_runtime": native_runtime,
            "scratch_feature_bytes": fit.path.stat().st_size + tune.path.stat().st_size,
            "binning": "Fit only; Tune reference=Fit; reuse bins across targets",
            "compare_opened": False,
            "provenance_scope": "scaled inputs bound here; source/scaler freeze belongs to ResearchStore",
        })
        dataset_options = {"execution": stage_binding["execution"]} if stage == "P3" else {}
        fit_dataset = _dataset(lgb, fit, fit_weights, params, **dataset_options)
        datasets.append(fit_dataset)
        fit.path.unlink()
        tune_dataset = _dataset(lgb, tune, tune_weights, params, reference=fit_dataset, **dataset_options)
        datasets.append(tune_dataset)
        tune.path.unlink()
        print(f"{recipe_id} bins ready: Fit={len(fit.targets)}, Tune={len(tune.targets)}, features={width}", flush=True)
        boosters, best_iterations, selections = _fit_boosters(
            lgb, recipe_id, recipe, params, fit, tune, fit_weights, tune_weights,
            fit_dataset, tune_dataset, output,
        )
        _write_json(output / "lgb_model.json", {
            "recipe_id": recipe_id, "stage": stage, "representation": REPRESENTATION,
            "stage_binding": stage_binding,
            "feature_count": width, "num_threads": params["num_threads"],
            "native_runtime": native_runtime,
            "selected_on": "tune", "compare_opened": False,
            "targets": selections, "total_wall_seconds": time.monotonic() - started,
            "total_process_cpu_seconds": time.process_time() - cpu_started,
        })
        return LGBModel(tuple(boosters), tuple(best_iterations), width, params["num_threads"], recipe_id, stage)
    finally:
        datasets.clear()
        gc.collect()
        # Remove only the two files this call owns. Unknown files stop cleanup.
        if scratch.parent != output or not scratch.name.startswith(".lgb-scratch-"):
            raise RuntimeError("scratch cleanup escaped this attempt directory")
        for name in ("fit.x.float32", "tune.x.float32"):
            (scratch / name).unlink(missing_ok=True)
        scratch.rmdir()


def _load_boosters(lgb, output, manifest):
    """Verify selected tree files and reconstruct boosters for a checked manifest."""
    boosters, iterations = [], []
    if len(manifest["targets"]) != 2:
        raise ValueError("LGB requires two selected models")
    for target, entry in enumerate(manifest["targets"]):
        if entry["target"] != f"t{target}" or entry["model_file"] != f"lgb_t{target}.txt":
            raise ValueError("unexpected target/model file order")
        path = output / entry["model_file"]
        if _sha256(path) != entry["model_sha256"]:
            raise ValueError(f"model checksum mismatch: {path.name}")
        booster = lgb.Booster(model_file=str(path))
        iteration = int(entry["best_iteration"])
        if iteration <= 0 or booster.num_trees() != iteration:
            raise ValueError("model tree count differs from selected iteration")
        if booster.num_feature() != manifest["feature_count"]:
            raise ValueError("model feature count differs from manifest")
        boosters.append(booster)
        iterations.append(iteration)
    return boosters, iterations


def load_lgb(output_dir) -> LGBModel:
    """Load the two frozen selected models and verify their saved checksums."""
    import lightgbm as lgb

    native_runtime = _native_runtime_binding(lgb)
    output = Path(output_dir).resolve()
    manifest = json.loads((output / "lgb_model.json").read_text(encoding="utf-8"))
    if manifest["native_runtime"] != native_runtime:
        raise ValueError("native LightGBM runtime changed after model selection")
    recipe_id = manifest["recipe_id"]
    # Original P1 manifests predate the explicit stage field; follow-ups cannot omit it.
    stage = manifest.get("stage", "P1" if recipe_id == RECIPE_ID else None)
    if (recipe_id not in RECIPE_STAGES or RECIPE_STAGES[recipe_id] != stage
            or manifest["representation"] != REPRESENTATION):
        raise ValueError("unsupported LGB recipe/stage model manifest")
    if stage == "P3":
        saved_binding = manifest.get("stage_binding", {})
        execution = saved_binding.get("execution", {}) if isinstance(saved_binding, dict) else {}
        decision_sha = saved_binding.get("p2_decision_sha256", "") if isinstance(saved_binding, dict) else ""
        if (type(manifest.get("num_threads")) is not int or manifest["num_threads"] != 8
                or not isinstance(execution, dict) or type(execution.get("num_threads")) is not int
                or execution["num_threads"] != 8
                or not isinstance(decision_sha, str) or len(decision_sha) != 64
                or any(char not in "0123456789abcdef" for char in decision_sha)):
            raise ValueError("P3 model lacks its frozen execution/decision binding")
        try:
            _validate_p3_execution(execution)
        except ValueError as error:
            raise ValueError("P3 model lacks its frozen execution/decision binding") from error
    boosters, iterations = _load_boosters(lgb, output, manifest)
    return LGBModel(tuple(boosters), tuple(iterations), manifest["feature_count"], manifest["num_threads"], recipe_id, stage)


def main(argv=None) -> None:
    """Run only after the coordinator binds this attempt and prepares its store."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--recipe-id", choices=tuple(RECIPE_STAGES), default=RECIPE_ID)
    args = parser.parse_args(argv)
    # Import order is material on Windows: PyArrow ships an older MSVC runtime.
    import lightgbm as lgb
    _native_runtime_binding(lgb)
    stage = RECIPE_STAGES[args.recipe_id]
    if stage == "P1":
        from .research import ResearchStore
        store = ResearchStore(stage="P1")
    else:
        from .research_stages import StageStore
        store = StageStore(stage)
    model = fit_lgb(store, args.output_dir, recipe_id=args.recipe_id)
    print(json.dumps({"recipe_id": model.recipe_id, "best_iterations": model.best_iterations,
                      "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
