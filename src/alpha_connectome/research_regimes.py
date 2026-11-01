"""Q-PREFIX4: observed prefix regimes, never the unavailable true q1--q4.

Task SPEC: implement/test this one P2 recipe, with no data access at import and
no fit CLI. Shared ResearchStore owns causal X1/scalers; WeightedMoments owns
weighted least squares. Neither supplies prefix routing, hence this module.
Coordinator owns stage preparation, control Ridge, binding and evaluation.
Only synthetic work is authorized in the initial implementation session.

Real use: make_binding(store, global_model, global_model_dir) returns a checked
snapshot; coordinator freezes it as output_dir/binding.json BEFORE fit_regimes.
This does not grant permission or open any evaluation role. Fit makes two
ordered whole-sequence Fit passes and fails on empty regimes/zero target weight.
Prediction accepts shared scaled X1. new_state/predict_chunk are for chunks of
ONE sequence; predict_sequence creates a fresh state. Raw history expansion is
always upstream, including every warm-up/unscored row.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

from .research_ridge import RidgeModel, WeightedMoments

SPEC = {
    "recipe_id": "Q-PREFIX4", "stage": "P2",
    "memberships": {"fit": 512, "tune": 128, "compare": 256},
    "interpretation": "four observed Fit-only regimes, not true q1-q4",
    "representation": "shared scaled X1, 448 columns; first112 identical to scaled X0",
    "prefix": "rows 0..98 inclusive, 112 X0 columns only",
    "score": "log(max(sqrt(mean_j(var_t(X0_scaled[0:99,j],ddof=0))),1e-6))",
    "score_dtype": "float64", "threshold_dtype": "float64 (routing metadata)",
    "thresholds": "np.quantile(Fit sequence scores,[.25,.5,.75],method='linear')",
    "route": "searchsorted(thresholds,score,side='right'); fixed from row99",
    "readouts": 4, "ridge_lambda": 0.001, "intercept": "unpenalized",
    "objective": "per group/target: sum(abs(clipped_y)*error^2)/sum(abs(clipped_y)) + .001*||coef||^2",
    "targets": "float32 then clip[-2,2], separate abs weights for t0/t1; training mask",
    "warmup": "global stage Ridge X1 predictions rows0..98; no specialist blend",
    "prediction": "float32 readout weights/arithmetic/output; common evaluator clips[-2,2]",
    "control": "same stage Fit/scaler Ridge X1 lambda=.001",
    "empty_group_policy": "fail; no threshold adjustment, fallback, new lambda or seed",
    "binding": "make_binding output frozen as binding.json before any real Fit read",
}
_ROOT = Path(__file__).resolve().parents[2]
_FEATURES, _PREFIX, _CHUNK = 448, 99, 4096
_THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
_ARTIFACTS = ("fit_manifest.json", "groups.json", "moments.npz", "weights.npz", "manifest.json")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def spec_sha256():
    return _digest(SPEC)


def _file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _save_arrays(path, **arrays):
    with Path(path).open("xb") as handle:
        np.savez(handle, **arrays)


def _inputs(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != _FEATURES or x.dtype != np.float32:
        raise ValueError("inputs must be shared scaled float32 (rows,448)")
    if not np.isfinite(x).all():
        raise ValueError("inputs contain NaN or Inf, including unscored rows")
    return x


def prefix_score(x):
    """Inspect ONLY first99 x first112; no target, mask, ID or future input."""
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] not in (112, _FEATURES) or x.dtype != np.float32 or len(x) < _PREFIX:
        raise ValueError("prefix needs at least99 shared float32 rows and 112 or448 columns")
    prefix = x[:_PREFIX, :112].astype(np.float64)
    if not np.isfinite(prefix).all():
        raise ValueError("prefix contains NaN or Inf")
    return float(np.log(max(np.sqrt(np.var(prefix, axis=0, ddof=0).mean()), 1e-6)))


def _array(value, shape, dtype, name):
    value = np.asarray(value)
    if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
        raise ValueError(f"invalid {name} shape, dtype or finite values")
    result = value.copy()
    result.flags.writeable = False
    return result


@dataclass
class RegimeState:
    """Caller-owned per-sequence state; use new_state() at every boundary."""
    rows: int = 0
    route: int | None = None
    prefix: np.ndarray = field(default_factory=lambda: np.empty((_PREFIX, 112), np.float32))


@dataclass(frozen=True)
class RegimeModel:
    thresholds: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray
    global_coefficients: np.ndarray
    global_intercept: np.ndarray

    def __post_init__(self):
        for name, shape, dtype in (
            ("thresholds", (3,), np.float64),
            ("coefficients", (4, _FEATURES, 2), np.float32),
            ("intercept", (4, 2), np.float32),
            ("global_coefficients", (_FEATURES, 2), np.float32),
            ("global_intercept", (2,), np.float32),
        ):
            object.__setattr__(self, name, _array(getattr(self, name), shape, dtype, name))
        if np.any(np.diff(self.thresholds) < 0):
            raise ValueError("thresholds must be ordered")

    @property
    def recipe_id(self):
        return SPEC["recipe_id"]

    def route_sequence(self, x):
        return int(np.searchsorted(self.thresholds, prefix_score(x), side="right"))

    def new_state(self):
        return RegimeState()

    def predict_chunk(self, x, state):
        """Return every row; route changes exactly once, after warm-up row98."""
        x = _inputs(x)
        if (not isinstance(state, RegimeState) or state.rows < 0
                or (state.rows < _PREFIX and state.route is not None)
                or (state.rows >= _PREFIX and state.route not in range(4))):
            raise ValueError("invalid per-sequence route state")
        result = np.empty((len(x), 2), np.float32)
        warm = min(len(x), max(_PREFIX - state.rows, 0))
        if warm:
            state.prefix[state.rows:state.rows + warm] = x[:warm, :112]
            result[:warm] = x[:warm] @ self.global_coefficients + self.global_intercept
            state.rows += warm
            if state.rows == _PREFIX:
                state.route = self.route_sequence(state.prefix)
        if warm < len(x):
            result[warm:] = x[warm:] @ self.coefficients[state.route] + self.intercept[state.route]
            state.rows += len(x) - warm
        if not np.isfinite(result).all():
            raise ValueError("nonfinite regime predictions")
        return result

    def predict_sequence(self, x):
        return self.predict_chunk(x, self.new_state())


def _fit_ids(store):
    ids = list(store.ids("fit"))
    if (not ids or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in ids)
            or len(ids) != len(set(ids))):
        raise ValueError("Fit membership must contain unique integer sequence IDs")
    return [int(v) for v in ids]


def _check_scalers(store):
    """Equality is checked, never inferred merely from matching dimensions."""
    scalers = getattr(store, "scalers", {})
    for rep, width in (("X0", 112), ("X1", _FEATURES)):
        if rep not in scalers or len(scalers[rep]) != 2:
            raise ValueError("shared X0/X1 scalers are required")
        for value in scalers[rep]:
            if np.asarray(value).shape != (width,) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError("invalid shared scaler")
        if np.any(scalers[rep][1] <= 0):
            raise ValueError("scaler must have positive scales")
    if any(not np.array_equal(a, b[:112]) for a, b in zip(scalers["X0"], scalers["X1"])):
        raise ValueError("first112 X1 scaler differs from X0; cannot route from X1")


def _check_global(global_model):
    if not isinstance(global_model, RidgeModel) or global_model.representation != "X1":
        raise ValueError("control must be the stage Ridge X1 model")
    _array(global_model.coefficients, (_FEATURES, 2), np.float32, "global coefficients")
    _array(global_model.intercept, (2,), np.float32, "global intercept")


def make_binding(store, global_model, global_model_dir):
    """Read-only concrete pre-fit snapshot; caller writes binding.json exclusively.

    Pass the main StageStore('P2'), not its neural seed view. Resolve the control
    through root/selections/P2-R1.json as written by research_followup.py; paths
    there are relative to root.parent (the common evidence directory). Requires
    frozen stage protocol/ready/scalers, selected Ridge X1 and its outer attempt
    binding. No sequence values are read and no permissions are manufactured.
    """
    ids = _fit_ids(store)
    _check_scalers(store)
    _check_global(global_model)
    protocol = getattr(store, "protocol", {})
    members = protocol.get("memberships", {})
    flat = [v for values in members.values() for v in values]
    if (store.stage != "P2" or protocol.get("status") != "frozen"
            or protocol.get("run_permission") is not True or members.get("fit") != ids
            or any(len(members.get(role, [])) != count for role, count in SPEC["memberships"].items())
            or any(type(v) is not int for v in flat) or len(flat) != len(set(flat))
            or protocol.get("membership_sha256") != _digest(members)):
        raise ValueError("expected frozen disjoint P2 whole-sequence membership")
    root = Path(store.root)
    if (root / "compare_open.json").exists():
        raise ValueError("P2 Compare already opened; cannot bind or fit this recipe")
    files = {name: _file_hash(root / name) for name in (
        "protocol.json", "ready.json", "recipes.json", "scaler_X0.npz", "scaler_X1.npz", "weight_mean.npy")}
    ready = json.loads((root / "ready.json").read_text(encoding="utf-8"))
    if (ready.get("status") != "ready" or ready.get("stage") != "P2"
            or ready.get("protocol_sha256") != files["protocol.json"]
            or protocol.get("source_recipe_sha256") != files["recipes.json"]
            or ready.get("weight_mean_sha256") != files["weight_mean.npy"]
            or json.loads((root / "protocol.json").read_text(encoding="utf-8")) != protocol
            or not np.array_equal(np.load(root / "weight_mean.npy", allow_pickle=False), store.weight_mean)):
        raise ValueError("shared preprocessing evidence changed")
    for rep in ("X0", "X1"):
        if ready.get("scaler_sha256", {}).get(rep) != files[f"scaler_{rep}.npz"]:
            raise ValueError("shared scaler hash changed")
        with np.load(root / f"scaler_{rep}.npz", allow_pickle=False) as arrays:
            if any(not np.array_equal(a, arrays[key]) for a, key in zip(store.scalers[rep], ("mean", "scale"))):
                raise ValueError("loaded scaler differs from frozen evidence")
    for key, name in (("preprocessing_code_sha256", "research.py"),
                      ("stage_preprocessing_code_sha256", "research_stages.py")):
        if protocol.get(key) != _file_hash(Path(__file__).with_name(name)):
            raise ValueError("shared preprocessing code changed")
    if not protocol.get("source") or any(str(seq) not in ready.get("source_array_hashes", {}) for seq in ids):
        raise ValueError("source provenance missing")
    recipe_id = "P2-R1"
    recipes = json.loads((root / "recipes.json").read_text(encoding="utf-8"))
    entry = recipes.get("recipes", {}).get(recipe_id, {})
    if (entry.get("family") != "R1" or entry.get("representation") != "X1"
            or entry.get("ridge_lambda") != .001 or entry.get("fit_intercept") is not True
            or entry.get("intercept_penalty") != 0 or entry.get("prediction_dtype") != "float32"):
        raise ValueError("frozen control entry must be P2-R1, X1, lambda=.001, free intercept")
    control_code = entry.get("code_sha256", {})
    required_code = {"scripts/research_followup.py", "src/alpha_connectome/research_ridge.py",
                     "src/alpha_connectome/research.py", "src/alpha_connectome/research_stages.py"}
    if not required_code.issubset(control_code):
        raise ValueError("control entry lacks runner/shared source provenance")
    for name, digest in control_code.items():
        path = (_ROOT / name).resolve()
        if not path.is_relative_to(_ROOT) or _file_hash(path) != digest:
            raise ValueError("control source changed after freeze")
    selection_path = root / "selections" / f"{recipe_id}.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("recipe_id") != recipe_id or selection.get("entry") != entry or not selection.get("locked_utc"):
        raise ValueError("control selection disagrees with frozen entry")
    control_dir = Path(global_model_dir).resolve()
    selected_dir = (root.parent / selection["model_dir"]).resolve()
    attempt_dir = (root.parent / selection["attempt_dir"]).resolve()
    if (selected_dir != control_dir or control_dir.parent != attempt_dir
            or not attempt_dir.is_relative_to(root.resolve())):
        raise ValueError("control model/attempt paths disagree with P2 selection")
    control_files = {name: _file_hash(control_dir / name) for name in ("moments.npz", "weights.npz", "manifest.json")}
    expected_artifacts = {(control_dir / name).relative_to(root.parent.resolve()).as_posix(): control_files[name]
                          for name in ("weights.npz", "manifest.json")}
    if selection.get("artifacts") != expected_artifacts:
        raise ValueError("control selection artifact checksums disagree")
    outer_path = attempt_dir / "binding.json"
    outer = json.loads(outer_path.read_text(encoding="utf-8"))
    if (outer.get("recipe_id") != recipe_id or outer.get("entry") != entry
            or outer.get("code_sha256") != control_code
            or outer.get("protocol_sha256") != files["protocol.json"]
            or outer.get("recipes_sha256") != files["recipes.json"]):
        raise ValueError("control outer binding disagrees with stage protocol or recipe")
    result = json.loads((control_dir / "manifest.json").read_text(encoding="utf-8"))
    if (result.get("recipe_id") != recipe_id or result.get("entry") != entry
            or result.get("fit_seq_ix") != ids or result.get("fit_rows") != len(ids) * (20_000 - _PREFIX)
            or result.get("input_rows") != len(ids) * 20_000
            or result.get("weights_sha256") != control_files["weights.npz"]):
        raise ValueError("control manifest disagrees with P2 entry, whole Fit membership or weights")
    with np.load(control_dir / "weights.npz", allow_pickle=False) as weights:
        saved = RidgeModel("X1", weights["coefficients"], weights["intercept"])
    if (not np.array_equal(saved.coefficients, global_model.coefficients)
            or not np.array_equal(saved.intercept, global_model.intercept)):
        raise ValueError("global control coefficients disagree with selected P2 weights")
    code = {path.relative_to(_ROOT).as_posix(): _file_hash(path) for path in (
        Path(__file__).resolve(), Path(__file__).with_name("research_ridge.py").resolve())}
    return {
        "status": "frozen", "run_permission": True, "recipe_id": SPEC["recipe_id"],
        "stage": "P2", "spec_sha256": spec_sha256(), "code_sha256": code,
        "fit_membership_sha256": _digest(ids), "membership_sha256": _digest(members),
        "shared_directory": str(root.resolve()), "shared_files": files,
        "source": protocol["source"], "global_model_directory": str(control_dir),
        "global_model_files": control_files,
        "global_model_selection": {"path": str(selection_path.resolve()), "sha256": _file_hash(selection_path)},
        "global_model_binding": {"path": str(outer_path), "sha256": _file_hash(outer_path)},
    }


def _binding(store, directory, global_model):
    if getattr(store, "protocol", None) is None:
        if getattr(store, "stage", None) != "synthetic-contract-test":
            raise ValueError("real fit requires frozen P2 protocol and binding.json")
        return {"synthetic_only": True}
    path = directory / "binding.json"
    if not path.is_file():
        raise ValueError("coordinator must freeze binding.json before real fit")
    binding = json.loads(path.read_text(encoding="utf-8"))
    expected = make_binding(store, global_model, binding["global_model_directory"])
    if any(binding.get(key) != value for key, value in expected.items()):
        raise ValueError("binding disagrees with frozen recipe, source, control or scaler")
    return {"synthetic_only": False, "extension": binding, "extension_sha256": _file_hash(path)}


def _fit_sequences(store, ids, fingerprints, synthetic):
    seen = []
    for seq_ix, x, y, mask in store.iter_sequences("fit", "X1"):
        if len(seen) >= len(ids) or seq_ix != ids[len(seen)]:
            raise ValueError("store order differs from ordered Fit membership")
        x, y, mask = _inputs(x), np.asarray(y), np.asarray(mask)
        if len(x) <= _PREFIX or (not synthetic and len(x) != 20_000):
            raise ValueError("expected complete sequences (20000 real rows) including warmup")
        if (y.shape != (len(x), 2) or mask.shape != (len(x),) or mask.dtype != np.bool_
                or np.any(mask[:_PREFIX])):
            raise ValueError("invalid targets/mask or scored warmup")
        if not np.isfinite(np.asarray(y[mask], np.float32)).all():
            raise ValueError("scored targets contain NaN or Inf")
        if not synthetic and not np.array_equal(mask, np.arange(len(x)) >= _PREFIX):
            raise ValueError("real training mask differs from need_prediction")
        # Hash all arrays to detect changes between the unsupervised/ridge passes.
        hashes = {}
        for key, values in (("X1", x), ("targets", y), ("mask", mask)):
            digest = hashlib.sha256(str((values.shape, values.dtype.str)).encode())
            for start in range(0, len(values), _CHUNK):
                digest.update(np.ascontiguousarray(values[start:start + _CHUNK]).tobytes())
            hashes[key] = digest.hexdigest()
        if seq_ix in fingerprints and hashes != fingerprints[seq_ix]:
            raise ValueError("Fit arrays changed between passes")
        fingerprints[seq_ix] = hashes
        seen.append(int(seq_ix))
        yield seq_ix, x, y, mask
    if seen != ids:
        raise ValueError("store did not yield complete ordered Fit membership")


def fit_regimes(store, output_dir, global_model):
    """Two Fit passes, no Tune/Compare reads; all three thread env vars must be4."""
    if any(os.environ.get(name) != "4" for name in _THREADS):
        raise RuntimeError("set OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=OMP_NUM_THREADS=4 before importing NumPy")
    ids = _fit_ids(store)
    _check_scalers(store)
    _check_global(global_model)
    weight_mean = np.asarray(store.weight_mean, np.float32)
    if weight_mean.shape != (2,) or not np.isfinite(weight_mean).all() or np.any(weight_mean <= 0):
        raise ValueError("shared Fit weight_mean must be finite and positive")
    directory = Path(output_dir)
    if any((directory / name).exists() for name in _ARTIFACTS):
        raise FileExistsError("regime evidence already exists; use a new attempt directory")
    binding = _binding(store, directory, global_model)
    directory.mkdir(parents=True, exist_ok=True)
    _write_json(directory / "fit_manifest.json", {
        "schema": "research_regimes_v1", "spec": SPEC, "spec_sha256": spec_sha256(),
        "stage": store.stage, "fit_seq_ix": ids, "fit_membership_sha256": _digest(ids),
        "code_sha256": _file_hash(__file__), "weighted_moments_code_sha256": _file_hash(Path(__file__).with_name("research_ridge.py")),
        "shared_binding": binding, "shared_fit_weight_mean": weight_mean.tolist(),
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "numpy_build": np.show_config(mode="dicts"), "chunk_rows": _CHUNK,
        "thread_environment": {name: os.environ[name] for name in _THREADS}, "thread_count_observed": False,
    })
    start, cpu_start = time.perf_counter(), time.process_time()
    fingerprints = {}
    scores = np.asarray([prefix_score(x) for _, x, _, _ in
                         _fit_sequences(store, ids, fingerprints, binding["synthetic_only"])], np.float64)
    thresholds = np.quantile(scores, [.25, .5, .75], method="linear")
    routes = np.searchsorted(thresholds, scores, side="right")
    groups = [[seq for seq, route in zip(ids, routes) if route == group] for group in range(4)]
    _write_json(directory / "groups.json", {
        "fit_seq_ix": ids, "fit_membership_sha256": _digest(ids), "scores_float64": scores.tolist(),
        "thresholds_float64": thresholds.tolist(), "routes": routes.tolist(),
        "fit_group_counts": [len(group) for group in groups], "group_seq_ix": groups,
        "group_membership_sha256": [_digest(group) for group in groups],
        "fit_array_sha256": fingerprints,
    })
    if any(not group for group in groups):
        raise ValueError("empty Fit regime; no threshold adjustment or fallback allowed")
    moments = [WeightedMoments(_FEATURES) for _ in range(4)]
    for position, (_, x, y, mask) in enumerate(_fit_sequences(store, ids, fingerprints, binding["synthetic_only"])):
        for offset in range(0, len(x), _CHUNK):
            end = offset + _CHUNK
            moments[routes[position]].update(x[offset:end], y[offset:end], mask[offset:end])
    rows = sum(m.rows for m in moments)
    if not rows or not np.allclose(sum(m.sum_w for m in moments) / rows, weight_mean, rtol=2e-7, atol=0):
        raise ValueError("accumulated weights disagree with shared Fit weight_mean")
    _save_arrays(directory / "moments.npz", **{
        f"group{group}_{key}": value for group, moment in enumerate(moments) for key, value in moment.arrays().items()})
    solutions = [moment.solve(.001) for moment in moments]
    coefficients64 = np.stack([s[0] for s in solutions])
    intercept64 = np.stack([s[1] for s in solutions])
    model = RegimeModel(thresholds, coefficients64.astype(np.float32), intercept64.astype(np.float32),
                        global_model.coefficients, global_model.intercept)
    _save_arrays(directory / "weights.npz", thresholds=model.thresholds, coefficients=model.coefficients,
                 intercept=model.intercept, global_coefficients=model.global_coefficients,
                 global_intercept=model.global_intercept, coefficients_float64=coefficients64, intercept_float64=intercept64)
    _write_json(directory / "manifest.json", {
        "schema": "research_regimes_v1", "status": "complete", "recipe_id": model.recipe_id,
        "spec_sha256": spec_sha256(), "fit_sequences": len(ids), "fit_group_counts": [len(group) for group in groups],
        "input_rows": sum(m.input_rows for m in moments), "fit_rows": rows,
        "group_fit_rows": [m.rows for m in moments], "group_weight_sum": [m.sum_w.tolist() for m in moments],
        "wall_seconds": time.perf_counter() - start, "process_cpu_seconds": time.process_time() - cpu_start,
        "files": {name: _file_hash(directory / name) for name in _ARTIFACTS[:-1]},
    })
    return model


def load_regimes(output_dir):
    """Verify completed artifacts; inference is independent of the source store."""
    directory = Path(output_dir)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("schema") != "research_regimes_v1" or manifest.get("status") != "complete"
            or manifest.get("recipe_id") != SPEC["recipe_id"] or manifest.get("spec_sha256") != spec_sha256()):
        raise ValueError("regime fit incomplete or different recipe")
    for name in _ARTIFACTS[:-1]:
        if _file_hash(directory / name) != manifest["files"][name]:
            raise ValueError(f"regime artifact checksum mismatch: {name}")
    prefit = json.loads((directory / "fit_manifest.json").read_text(encoding="utf-8"))
    groups = json.loads((directory / "groups.json").read_text(encoding="utf-8"))
    if (prefit["spec"] != SPEC or prefit["spec_sha256"] != spec_sha256()
            or groups["fit_seq_ix"] != prefit["fit_seq_ix"]
            or groups["fit_membership_sha256"] != _digest(prefit["fit_seq_ix"])):
        raise ValueError("regime recipe/membership evidence disagrees")
    with np.load(directory / "weights.npz", allow_pickle=False) as weights:
        model = RegimeModel(**{key: weights[key] for key in (
            "thresholds", "coefficients", "intercept", "global_coefficients", "global_intercept")})
    if not np.array_equal(model.thresholds, np.asarray(groups["thresholds_float64"], np.float64)):
        raise ValueError("threshold evidence disagrees")
    return model
