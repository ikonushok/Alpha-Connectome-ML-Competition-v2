"""Fail-closed fit runner for the frozen H2 t1-only hidden-state ridge.

Importing this module performs no file or data access.  The only executable
scientific stage is one fit from the already sealed H1/r4 sufficient moments.
It requires a future stage-specific authorization and never opens U512.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from .research import file_hash, utc_now, write_json
from .research_joint_hidden_meta_head import (
    FEATURES,
    MOMENT_DIM,
    PACKED,
    RIDGE_LAMBDA,
    build_head_features,
    pack_symmetric,
    unpack_symmetric,
)


ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "configs/experiment_h2_t1_hidden_head_v1.freeze.json"
ROUTE_ACCEPTANCE = ROOT / "configs/experiment_h2_t1_hidden_head_v1.route_acceptance.json"
U512_INVARIANT = ROOT / "configs/experiment_h2_t1_hidden_head_v1.u512_invariant.json"
SOURCE_AMENDMENT = ROOT / "configs/experiment_h2_t1_hidden_head_v1.source_amendment.json"
IMPLEMENTATION_FREEZE = ROOT / "configs/experiment_h2_t1_hidden_head_v1.implementation.r3.freeze.json"
EVIDENCE = ROOT / "artifacts/runs/research_v2/h2_t1_hidden_head_20261109"
ATTEMPT = EVIDENCE / "attempt_001"
CACHE = ROOT / "artifacts/runs/research_v2/joint_hidden_meta_head_20261109/attempt_001"
TARGET = 1
FIT_PERMISSIONS = {
    "cached_statistics_fit_read": True,
    "model_fit": True,
    "external_data_read": False,
    "Meta_feature_generation": False,
    "Meta_score": False,
    "research_inference": False,
    "U512_read_or_score": False,
    "Screen": False,
    "Confirm": False,
    "submission": False,
    "results_table_edit": False,
    "git_publish": False,
}


def _read_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _canonical_hash(value) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _verify_payload(value: Mapping, schema: str) -> None:
    payload = dict(value)
    expected = payload.pop("payload_sha256", None)
    if value.get("schema") != schema or expected != _canonical_hash(payload):
        raise ValueError(f"invalid {schema} payload")


def _bound_path(name: str) -> Path:
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError(f"bound repository file missing: {name}")
    return path


def _verify_binding(name: str, binding: Mapping) -> None:
    path = _bound_path(name)
    if path.stat().st_size != binding.get("bytes") or file_hash(path) != binding.get("sha256"):
        raise ValueError(f"bound repository file changed: {name}")


def verify_recipe(*, verify_sources: bool = True) -> dict:
    """Verify the immutable no-run H2 recipe without opening a model or dataset."""
    recipe = _read_json(RECIPE)
    _verify_payload(recipe, "h2_asymmetric_hidden_head_recipe_v1")
    if (recipe.get("status") != "scientific_recipe_frozen_execution_closed"
            or recipe.get("experiment_id") != "H2-T1-HIDDEN-RIDGE-S17-L001"
            or recipe.get("model", {}).get("trained_target_indices") != [TARGET]
            or recipe.get("model", {}).get("fit_count") != 1
            or recipe.get("model", {}).get("ridge_lambda") != RIDGE_LAMBDA
            or recipe.get("feature_contract", {}).get("predictors") != FEATURES
            or any(recipe.get("permissions", {}).values())):
        raise ValueError("H2 scientific recipe changed or opened a permission")
    if verify_sources:
        amendment = _read_json(SOURCE_AMENDMENT)
        _verify_payload(amendment, "h2_t1_hidden_head_source_amendment_v1")
        overrides = amendment.get("overrides", {})
        if (amendment.get("status") != "frozen_test_only_drift_allowlist_execution_closed"
                or amendment.get("recipe_sha256") != file_hash(RECIPE)
                or amendment.get("recipe_payload_sha256") != recipe["payload_sha256"]
                or set(overrides) != {"tests/test_research_joint_hidden_meta_head.py"}
                or any(amendment.get("permissions", {}).values())):
            raise ValueError("H2 source amendment changed or widened scope")
        for name, binding in recipe["source_bindings"].items():
            effective = binding
            if name in overrides:
                override = overrides[name]
                if (override.get("frozen_sha256") != binding.get("sha256")
                        or override.get("frozen_bytes") != binding.get("bytes")
                        or override.get("classification")
                        != "test-only; not imported by the H2 runner or fit graph"):
                    raise ValueError("H2 source amendment disagrees with frozen binding")
                effective = {"sha256": override.get("current_sha256"),
                             "bytes": override.get("current_bytes")}
            _verify_binding(name, effective)
    return recipe


def verify_route_acceptance(recipe: Mapping | None = None) -> dict:
    """Verify that the user selected the minimal development-only H2 route."""
    recipe = verify_recipe() if recipe is None else recipe
    route = _read_json(ROUTE_ACCEPTANCE)
    _verify_payload(route, "h2_design_route_acceptance_v1")
    binding = route.get("recipe_binding", {})
    if (route.get("status") != "design_route_accepted_execution_closed"
            or route.get("accepted_route", {}).get("independent_confirmation") is not False
            or route.get("authorization_document") is not False
            or route.get("opens_execution_gate") is not False
            or any(route.get("permissions", {}).values())
            or binding.get("path") != RECIPE.relative_to(ROOT).as_posix()
            or binding.get("sha256") != file_hash(RECIPE)
            or binding.get("payload_sha256") != recipe["payload_sha256"]):
        raise ValueError("H2 route acceptance changed or opened execution")
    return route


def verify_u512_invariant(recipe: Mapping | None = None) -> dict:
    """Verify that exact ordered U512 remains the permanent common membership."""
    recipe = verify_recipe() if recipe is None else recipe
    invariant = _read_json(U512_INVARIANT)
    _verify_payload(invariant, "h2_exact_u512_common_control_invariant_v1")
    fixed = invariant.get("invariant", {})
    manifest = invariant.get("universal_manifest", {})
    binding = invariant.get("recipe_binding", {})
    if (invariant.get("status") != "frozen_project_invariant_execution_closed"
            or fixed.get("membership") != "exact ordered U512"
            or fixed.get("membership_sha256") != recipe["comparison_binding"]["u512"]["membership_sha256"]
            or fixed.get("sequence_count") != 512
            or fixed.get("replace_membership") is not False
            or fixed.get("redefine_membership") is not False
            or fixed.get("alternative_common_control_membership") is not False
            or manifest.get("path") != "configs/universal_compare_u512.json"
            or binding.get("sha256") != file_hash(RECIPE)
            or binding.get("payload_sha256") != recipe["payload_sha256"]
            or any(invariant.get("permissions", {}).values())):
        raise ValueError("exact U512 common-control invariant changed")
    _verify_binding(manifest["path"], manifest)
    universal = _read_json(ROOT / manifest["path"])
    if (universal.get("membership_sha256") != fixed["membership_sha256"]
            or _canonical_hash(universal.get("ordered_seq_ix")) != fixed["membership_sha256"]
            or len(set(universal.get("ordered_seq_ix", []))) != fixed["sequence_count"]
            or universal.get("sequence_count") != fixed["sequence_count"]
            or universal.get("processed_rows") != fixed["processed_rows"]
            or universal.get("scored_rows") != fixed["scored_rows"]):
        raise ValueError("universal U512 manifest differs from the permanent H2 binding")
    return invariant


def verify_implementation(recipe: Mapping | None = None, route: Mapping | None = None) -> dict:
    """Verify the implementation seal and every source bound by it."""
    recipe = verify_recipe() if recipe is None else recipe
    route = verify_route_acceptance(recipe) if route is None else route
    invariant = verify_u512_invariant(recipe)
    freeze = _read_json(IMPLEMENTATION_FREEZE)
    _verify_payload(freeze, "h2_t1_hidden_head_implementation_freeze_v1")
    if (freeze.get("status") != "implementation_frozen_execution_closed"
            or freeze.get("recipe_sha256") != file_hash(RECIPE)
            or freeze.get("recipe_payload_sha256") != recipe["payload_sha256"]
            or freeze.get("route_acceptance_sha256") != file_hash(ROUTE_ACCEPTANCE)
            or freeze.get("route_acceptance_payload_sha256") != route["payload_sha256"]
            or freeze.get("u512_invariant_sha256") != file_hash(U512_INVARIANT)
            or freeze.get("u512_invariant_payload_sha256") != invariant["payload_sha256"]
            or freeze.get("source_amendment_sha256") != file_hash(SOURCE_AMENDMENT)
            or any(freeze.get("permissions", {}).values())):
        raise ValueError("H2 implementation freeze changed or opened execution")
    for name, binding in freeze["files"].items():
        _verify_binding(name, binding)
    return freeze


def verify_authorization(path: Path | str | None) -> tuple[dict, dict, dict, dict]:
    """Require a future exact fit-only authorization before cache or output I/O."""
    if path is None:
        raise PermissionError("separate H2 t1-only fit authorization is required")
    try:
        authorization_path = _bound_path(str(path))
    except ValueError as error:
        raise PermissionError("H2 authorization must be an existing repository file") from error
    recipe = verify_recipe()
    route = verify_route_acceptance(recipe)
    implementation = verify_implementation(recipe, route)
    authorization = _read_json(authorization_path)
    _verify_payload(authorization, "h2_t1_hidden_head_fit_authorization_v1")
    if (authorization.get("experiment_id") != recipe["experiment_id"]
            or authorization.get("stage") != "fit_t1_only"
            or authorization.get("attempt") != 1
            or authorization.get("recipe_sha256") != file_hash(RECIPE)
            or authorization.get("route_acceptance_sha256") != file_hash(ROUTE_ACCEPTANCE)
            or authorization.get("implementation_freeze_sha256") != file_hash(IMPLEMENTATION_FREEZE)
            or authorization.get("permissions") != FIT_PERMISSIONS
            or authorization.get("output_directory") != ATTEMPT.relative_to(ROOT).as_posix()
            or not isinstance(authorization.get("user_command"), str)
            or not authorization["user_command"].strip()):
        raise PermissionError("authorization does not bind exact H2 fit-only scope")
    preflight_name = authorization.get("preflight_path")
    if not isinstance(preflight_name, str):
        raise PermissionError("authorization must bind a completed H2 preflight")
    preflight_path = _bound_path(preflight_name)
    if file_hash(preflight_path) != authorization.get("preflight_sha256"):
        raise PermissionError("authorized H2 preflight changed")
    preflight = _read_json(preflight_path)
    _verify_payload(preflight, "h2_t1_hidden_head_preflight_v1")
    if (preflight.get("status") != "READY_FOR_EXACT_FIT"
            or preflight.get("recipe_sha256") != file_hash(RECIPE)
            or preflight.get("implementation_freeze_sha256") != file_hash(IMPLEMENTATION_FREEZE)
            or preflight.get("device") != "cuda:0"
            or preflight.get("fit_scope") != "one t1-only ridge"):
        raise PermissionError("H2 preflight does not admit the exact fit")
    try:
        observed = datetime.fromisoformat(preflight["observed_utc"].replace("Z", "+00:00"))
    except (KeyError, TypeError, ValueError) as error:
        raise PermissionError("H2 preflight lacks a valid UTC timestamp") from error
    age = (datetime.now(timezone.utc) - observed.astimezone(timezone.utc)).total_seconds()
    if not 0 <= age <= 3600:
        raise PermissionError("H2 preflight must be no more than one hour old")
    review_specs = (
        ("leakage_review", "h2_t1_hidden_head_fit_leakage_review_v1",
         "PASS_WITH_RISKS_FOR_EXACT_FIT"),
        ("validation_review", "h2_t1_hidden_head_fit_validation_review_v1",
         "PASS_WITH_RISKS_FOR_EXACT_FIT"),
    )
    for key, schema, status in review_specs:
        review_name = authorization.get(f"{key}_path")
        if not isinstance(review_name, str):
            raise PermissionError(f"authorization must bind {key}")
        review_path = _bound_path(review_name)
        if file_hash(review_path) != authorization.get(f"{key}_sha256"):
            raise PermissionError(f"authorized {key} changed")
        review = _read_json(review_path)
        _verify_payload(review, schema)
        if (review.get("status") != status
                or review.get("recipe_sha256") != file_hash(RECIPE)
                or review.get("implementation_freeze_sha256") != file_hash(IMPLEMENTATION_FREEZE)
                or review.get("preflight_sha256") != file_hash(preflight_path)
                or review.get("fit_scope") != "one t1-only ridge"
                or review.get("U512_read_or_score") is not False):
            raise PermissionError(f"{key} does not admit the exact H2 fit")
    return recipe, implementation, authorization, preflight


def _verify_live_fit_device(preflight: Mapping) -> None:
    """Match the live CUDA runtime to the separately frozen fresh preflight."""
    import torch

    if (not torch.cuda.is_available()
            or str(torch.__version__) != preflight.get("torch")
            or str(torch.version.cuda) != preflight.get("cuda")
            or torch.backends.cudnn.version() != preflight.get("cudnn")
            or torch.cuda.get_device_name(0) != preflight.get("device_name")
            or list(torch.cuda.get_device_capability(0)) != preflight.get("compute_capability")):
        raise RuntimeError("live CUDA backend differs from the authorized H2 preflight")


def build_t1_features(fast, e10, upper, lower, *, warmup=99) -> np.ndarray:
    """Reuse the frozen H1 order but expose only the t1 predictor matrix."""
    return build_head_features(fast, e10, upper, lower, warmup=warmup)[TARGET]


def extract_t1_state(weight, mean, packed, index: int) -> dict:
    """Read exactly target axis 1 from one per-sequence r4 moment record."""
    result = {
        "weight": float(np.asarray(weight[index, TARGET], np.float64)),
        "mean": np.asarray(mean[index, TARGET], np.float64),
        "packed_scatter": np.asarray(packed[index, TARGET], np.float64),
    }
    if (result["mean"].shape != (MOMENT_DIM,)
            or result["packed_scatter"].shape != (PACKED,)
            or not np.isfinite(result["weight"])
            or result["weight"] <= 1e-8
            or not np.isfinite(result["mean"]).all()
            or not np.isfinite(result["packed_scatter"]).all()):
        raise ValueError("invalid cached t1 sufficient moments")
    diagonal = np.diag(unpack_symmetric(result["packed_scatter"]))
    tolerance = max(1.0, float(np.max(np.abs(diagonal)))) * 1e-12
    if np.min(diagonal) < -tolerance:
        raise ValueError("cached t1 scatter has a negative diagonal")
    return result


def merge_t1_moments(states: Iterable[Mapping]) -> dict:
    """Merge scalar-target centered moments in the supplied deterministic order."""
    total = 0.0
    mean = np.zeros(MOMENT_DIM, np.float64)
    scatter = np.zeros((MOMENT_DIM, MOMENT_DIM), np.float64)
    count = 0
    for state in states:
        weight = float(state["weight"])
        current_mean = np.asarray(state["mean"], np.float64)
        current_scatter = unpack_symmetric(state["packed_scatter"])
        if (not np.isfinite(weight) or weight <= 1e-8
                or current_mean.shape != (MOMENT_DIM,)
                or not np.isfinite(current_mean).all()
                or not np.isfinite(current_scatter).all()):
            raise ValueError("invalid t1 moment state")
        combined = total + weight
        delta = current_mean - mean
        scatter += current_scatter + (total * weight / combined) * np.outer(delta, delta)
        mean += (weight / combined) * delta
        total = combined
        count += 1
    if not count:
        raise ValueError("at least one t1 moment state is required")
    return {"weight": total, "mean": mean,
            "packed_scatter": pack_symmetric(scatter), "states": count}


def fit_t1_ridge_gpu(state: Mapping, *, device="cuda:0") -> dict:
    """Fit exactly one standardized t1 affine ridge on CUDA float64."""
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (None, ":4096:8"):
        raise RuntimeError("incompatible CUBLAS_WORKSPACE_CONFIG")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    selected = torch.device(device)
    if selected.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("H2 t1 ridge fit requires CUDA; CPU fallback is forbidden")
    weight = float(state["weight"])
    mean = np.asarray(state["mean"], np.float64)
    packed = np.asarray(state["packed_scatter"], np.float64)
    if (not np.isfinite(weight) or weight <= 1e-8
            or mean.shape != (MOMENT_DIM,) or packed.shape != (PACKED,)
            or not np.isfinite(mean).all() or not np.isfinite(packed).all()):
        raise ValueError("invalid merged H2 t1 moments")
    covariance = unpack_symmetric(packed) / weight
    variance = np.diag(covariance)[1:]
    active = np.isfinite(variance) & (variance > 1e-24)
    if not active.any():
        raise ValueError("all H2 t1 ridge features are inactive")
    scale = np.sqrt(variance[active])
    xx = covariance[1:, 1:][np.ix_(active, active)] / np.outer(scale, scale)
    xy = covariance[1:, 0][active] / scale
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    matrix = torch.as_tensor(xx, dtype=torch.float64, device=selected)
    matrix.diagonal().add_(RIDGE_LAMBDA)
    right = torch.as_tensor(xy, dtype=torch.float64, device=selected)
    factor, info = torch.linalg.cholesky_ex(matrix)
    if int(info.item()) != 0:
        raise RuntimeError("H2 t1 ridge Cholesky failed; no fallback is permitted")
    standardized = torch.cholesky_solve(right[:, None], factor)[:, 0]
    residual = float(torch.max(torch.abs(matrix @ standardized - right)).item())
    if not np.isfinite(residual) or residual > 1e-10:
        raise RuntimeError("H2 t1 ridge normal-equation residual exceeds the frozen limit")
    coefficients = np.zeros(FEATURES, np.float64)
    coefficients[active] = standardized.cpu().numpy() / scale
    intercept = float(mean[0] - mean[1:] @ coefficients)
    if not np.isfinite(coefficients).all() or not np.isfinite(intercept):
        raise FloatingPointError("nonfinite H2 t1 ridge solution")
    return {
        "target": TARGET,
        "coefficients": coefficients,
        "intercept": intercept,
        "active": active,
        "device": str(selected),
        "dtype": "torch.float64",
        "ridge_lambda": RIDGE_LAMBDA,
        "normal_equation_max_abs_residual": residual,
    }


def predict_t1_gpu(features, model: Mapping, *, device="cuda:0") -> np.ndarray:
    """Apply the single H2 t1 head on CUDA and return clipped float32 values."""
    import torch

    selected = torch.device(device)
    if selected.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("H2 t1 inference requires CUDA")
    values = np.asarray(features)
    coefficients = np.asarray(model.get("coefficients"))
    intercept = model.get("intercept")
    if (values.ndim != 2 or values.shape[1] != FEATURES or values.dtype != np.float32
            or not np.isfinite(values).all()
            or coefficients.shape != (FEATURES,) or coefficients.dtype != np.float64
            or not np.isfinite(coefficients).all() or not np.isfinite(intercept)):
        raise ValueError("invalid H2 t1 inference inputs")
    with torch.inference_mode():
        x = torch.as_tensor(values, dtype=torch.float64, device=selected)
        beta = torch.as_tensor(coefficients, dtype=torch.float64, device=selected)
        prediction = (x @ beta + float(intercept)).to(torch.float32).clamp(-2, 2)
    return prediction.cpu().numpy()


def compose_asymmetric_predictions(fast, t1_prediction) -> np.ndarray:
    """Copy FAST t0 bit-for-bit and replace only t1 with the learned output."""
    fast = np.asarray(fast)
    t1_prediction = np.asarray(t1_prediction)
    if (fast.ndim != 2 or fast.shape[1] != 2 or fast.dtype != np.float32
            or t1_prediction.shape != (len(fast),) or t1_prediction.dtype != np.float32
            or not np.isfinite(fast).all() or not np.isfinite(t1_prediction).all()):
        raise ValueError("finite float32 FAST [rows,2] and t1 [rows] are required")
    result = np.empty_like(fast)
    result[:, 0] = fast[:, 0]
    result[:, 1] = t1_prediction
    if not np.array_equal(result[:, 0].view(np.uint32), fast[:, 0].view(np.uint32)):
        raise AssertionError("H2 changed frozen FAST t0 bits")
    return result


def development_gate(candidate: Mapping, control: Mapping, bootstrap_mean_delta,
                     *, t0_bitwise_identity: bool) -> dict:
    """Apply the frozen exploratory U512 gate without opening evaluation data."""
    values = np.asarray(bootstrap_mean_delta, np.float64)
    if values.shape != (2000,) or not np.isfinite(values).all():
        raise ValueError("exactly 2000 finite paired mean deltas are required")
    delta = {key: float(candidate[key] - control[key]) for key in ("wp_t0", "wp_t1", "wp")}
    ci = np.quantile(values, [0.025, 0.975]).tolist()
    gates = {
        "t0_bitwise_identity_all_rows": bool(t0_bitwise_identity),
        "candidate_t1_strictly_above_FAST": delta["wp_t1"] > 0,
        "candidate_mean_strictly_above_FAST": delta["wp"] > 0,
        "paired95_mean_delta_lower_strictly_above_zero": ci[0] > 0,
    }
    return {"decision": "DEVELOPMENT_PASS" if all(gates.values()) else "STOP",
            "delta": delta, "paired95_mean_delta": ci, "gates": gates,
            "development_reused": True, "independent_holdout_claim": False}


def _load_cached_moments(recipe: Mapping):
    files = recipe["training_input"]["files"]
    for binding in files.values():
        _verify_binding(binding["path"], binding)
    reference = recipe["training_input"]["membership_crosscheck"]["source"]
    _verify_binding(reference["path"], reference)
    weight = np.load(CACHE / "feature_weight.npy", mmap_mode="r", allow_pickle=False)
    mean = np.load(CACHE / "feature_mean.npy", mmap_mode="r", allow_pickle=False)
    packed = np.load(CACHE / "feature_scatter_upper.npy", mmap_mode="r", allow_pickle=False)
    if (weight.shape != (2048, 2) or weight.dtype != np.float64
            or mean.shape != (2048, 2, MOMENT_DIM) or mean.dtype != np.float64
            or packed.shape != (2048, 2, PACKED) or packed.dtype != np.float64):
        raise ValueError("H1/r4 cached moment shape or dtype changed")
    with np.load(CACHE / "oof_score_moments.npz", allow_pickle=False) as check:
        seq_ix = check["seq_ix"].copy()
        rows = check["rows"].copy()
    split = _read_json(ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/split.json")
    meta = np.asarray(split["memberships"]["meta"], np.int64)
    if (not np.array_equal(seq_ix, meta) or not np.array_equal(rows, np.full(2048, 19901))):
        raise ValueError("cached H2 membership or scored-row count changed")
    return weight, mean, packed, split


def run_fit(authorization_path: Path | str | None) -> dict:
    """Run one authorized t1 fit from cached moments; never score Meta or U512."""
    recipe, implementation, authorization, preflight = verify_authorization(authorization_path)
    authorization_file = _bound_path(str(authorization_path))
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (None, ":4096:8"):
        raise RuntimeError("incompatible CUBLAS_WORKSPACE_CONFIG")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    _verify_live_fit_device(preflight)
    weight, mean, packed, split = _load_cached_moments(recipe)
    if ATTEMPT.exists():
        raise FileExistsError("H2 attempt_001 already exists; evidence is immutable")
    folds = _read_json(ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/folds.json")
    meta = split["memberships"]["meta"]
    owner = {seq_ix: fold for fold in range(4) for seq_ix in folds["folds"][str(fold)]}
    if set(owner) != set(meta):
        raise ValueError("H2 folds no longer partition exact Meta2048")
    order = [[index for index, seq_ix in enumerate(meta) if owner[seq_ix] == fold]
             for fold in range(4)]
    fold_states = [merge_t1_moments(
        extract_t1_state(weight, mean, packed, index) for index in indices)
        for indices in order]
    merged = merge_t1_moments(fold_states)
    ATTEMPT.mkdir(parents=True)
    from .research_scale_io import Ledger
    ledger = Ledger(ATTEMPT)
    try:
        execution = {
            "schema": "h2_t1_hidden_head_execution_v1",
            "status": "frozen_before_fit",
            "created_utc": utc_now(),
            "recipe_sha256": file_hash(RECIPE),
            "implementation_freeze_sha256": file_hash(IMPLEMENTATION_FREEZE),
            "authorization_sha256": file_hash(authorization_file),
            "preflight_sha256": file_hash(_bound_path(authorization["preflight_path"])),
            "leakage_review_sha256": file_hash(_bound_path(authorization["leakage_review_path"])),
            "validation_review_sha256": file_hash(_bound_path(authorization["validation_review_path"])),
            "permissions": authorization["permissions"],
            "implementation_payload_sha256": implementation["payload_sha256"],
            "preflight_payload_sha256": preflight["payload_sha256"],
        }
        execution["payload_sha256"] = _canonical_hash(execution)
        write_json(ATTEMPT / "execution.freeze.json", execution, exclusive=True)
        ledger.append("fit_started", execution_sha256=file_hash(ATTEMPT / "execution.freeze.json"))
        model = fit_t1_ridge_gpu(merged, device="cuda:0")
        with (ATTEMPT / "model.npz").open("xb") as stream:
            np.savez(stream, coefficients=model["coefficients"],
                     intercept=np.asarray(model["intercept"], np.float64),
                     active=model["active"])
        ledger.append("fit_complete", model_sha256=file_hash(ATTEMPT / "model.npz"))
        result = {
            "schema": "h2_t1_hidden_head_fit_result_v1",
            "status": "FIT_COMPLETE_EVALUATION_CLOSED",
            "target": TARGET,
            "training_sequences": 2048,
            "training_rows": 40_757_248,
            "merged_states": merged["states"],
            "active_features": int(model["active"].sum()),
            "ridge_lambda": RIDGE_LAMBDA,
            "normal_equation_max_abs_residual": model["normal_equation_max_abs_residual"],
            "model_sha256": file_hash(ATTEMPT / "model.npz"),
            "Meta_scored": False,
            "U512_opened": False,
            "development_result": None,
        }
        write_json(ATTEMPT / "result.json", result, exclusive=True)
        ledger.append("execution_complete", result_sha256=file_hash(ATTEMPT / "result.json"))
        return result
    except BaseException as error:
        ledger.append("execution_failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        ledger.close()

