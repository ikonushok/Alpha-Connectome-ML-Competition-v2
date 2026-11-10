"""Frozen A14-v2 predicted-scale conditional blend research.

The experiment reuses immutable A10C/A10L/LIN Meta OOF predictions and the
already-saved causal prefix-only route.  It never fits a scientific model and
never opens U512 during selection.  Route moments are sufficient for a nested
coordinate search; the acceptance gate is then replayed with exact float32
predictions on the same held folds.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tomllib
from typing import Iterable

import numpy as np

from .data import SEQUENCE_LENGTH
from .metric import GlobalWeightedPearson
from .research import (MOMENT_NAMES, canonical_hash, file_hash, paired_comparison,
                       utc_now, write_json)
from .research_residual_ensemble import SIMPLEX, convex_prediction


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiment_a14_scale_blend_v1.toml"
RESOURCE_POLICY = ROOT / "configs/experiment_a14_scale_blend_resources_v1.json"
SUPERSEDED_FREEZE = ROOT / "configs/experiment_a14_scale_blend_v1.r7.freeze.json"
FREEZE = ROOT / "configs/experiment_a14_scale_blend_v1.r8.freeze.json"
AUTHORIZATION = ROOT / "configs/experiment_a14_scale_blend_v1.r8.authorization.json"
LEAKAGE_REVIEW = ROOT / "configs/experiment_a14_scale_blend_v1.r8.leakage_review.json"
VALIDATION_REVIEW = ROOT / "configs/experiment_a14_scale_blend_v1.r8.validation_review.json"
OUTPUT = ROOT / "artifacts/runs/a14_scale_blend_20261104"
SCALE_ROOT = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101"
SCALE_RUN = SCALE_ROOT / "base_meta"
A10C_RUN = ROOT / "artifacts/runs/residual_catboost_a10c_20261102"
A10L_RUN = ROOT / "artifacts/runs/residual_lgb_a10l_20261102_r2"
A14_RUN = ROOT / "artifacts/runs/residual_ensemble_a14r11_20261104"
SOURCE_NAMES = ("A10C", "A10L", "LIN")
RHO_GRID = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], np.float64)
ROUTES = 4
TARGETS = 2
MIN_ROUTE_SEQUENCES = 96
MAX_COORDINATE_PASSES = 4


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _config() -> dict:
    return tomllib.loads(CONFIG.read_text(encoding="utf-8-sig"))


def _digest(value) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _fold_values(folds: dict) -> list[list[int]]:
    value = folds["folds"]
    return value if isinstance(value, list) else [value[str(index)] for index in range(4)]


def _source_paths() -> dict[str, Path]:
    return {
        "meta_split": SCALE_ROOT / "split.json",
        "meta_folds": SCALE_ROOT / "folds.json",
        "meta_manifest": SCALE_RUN / "meta_predictions/manifest.json",
        "a10c_oof": A10C_RUN / "oof/A10C.npy",
        "a10l_oof": A10L_RUN / "oof/A10L.npy",
        "lin_oof": SCALE_RUN / "oof/LIN.npy",
        "a10c_oof_result": A10C_RUN / "oof/result.json",
        "a10l_oof_result": A10L_RUN / "oof/result.json",
        "a14_selection": A14_RUN / "meta_selection/selection.json",
        "a14_leaders": A14_RUN / "meta_selection/leaders.json",
        "metric": ROOT / "src/alpha_connectome/metric.py",
        "data_contract": ROOT / "docs/data_contract.md",
        "config": CONFIG,
        "resource_policy": RESOURCE_POLICY,
        "implementation": Path(__file__),
        "cli": ROOT / "scripts/prepare_a14_scale_blend.py",
        "tests": ROOT / "tests/test_research_a14_scale_blend.py",
        # Complete imported/runtime closure for the three executable stages.
        # Mutable coordination state is deliberately not frozen; its schemas,
        # admission code and immutable policies are.
        "runtime_data": ROOT / "src/alpha_connectome/data.py",
        "runtime_features": ROOT / "src/alpha_connectome/features.py",
        "runtime_paths": ROOT / "src/alpha_connectome/paths.py",
        "runtime_research": ROOT / "src/alpha_connectome/research.py",
        "runtime_residual_ensemble": ROOT / "src/alpha_connectome/research_residual_ensemble.py",
        "runtime_residual_ensemble_resources": ROOT / "src/alpha_connectome/research_residual_ensemble_resources.py",
        "runtime_parallel": ROOT / "src/alpha_connectome/research_parallel.py",
        "runtime_catboost_resources": ROOT / "src/alpha_connectome/research_catboost_resources.py",
        "runtime_queue_resources": ROOT / "src/alpha_connectome/research_queue_resources.py",
        "runtime_scale_resources": ROOT / "src/alpha_connectome/research_scale_resources.py",
        "runtime_scale_io": ROOT / "src/alpha_connectome/research_scale_io.py",
        "runtime_catboost_residual": ROOT / "src/alpha_connectome/research_catboost_residual.py",
        "runtime_scale_compare": ROOT / "src/alpha_connectome/research_scale_compare.py",
        "runtime_scale_experiment": ROOT / "src/alpha_connectome/research_scale_experiment.py",
        "runtime_scale": ROOT / "src/alpha_connectome/research_scale.py",
        "runtime_residual": ROOT / "src/alpha_connectome/research_residual.py",
        "runtime_catboost_policy": ROOT / "configs/experiment_catboost_resources_v1.json",
        "runtime_catboost_resource_freeze": ROOT / "configs/experiment_catboost_resources_v1.r12.freeze.json",
        "runtime_catboost_config": ROOT / "configs/experiment_catboost_residual_v1.toml",
        "runtime_catboost_freeze": ROOT / "configs/experiment_catboost_residual_v1.r13.freeze.json",
        "context_router": ROOT / "agents/context_router.md",
        "experiment_manager": ROOT / "agents/experiment_manager.md",
        "leakage_reviewer": ROOT / "agents/leakage_reproducibility_reviewer.md",
        "validation_reviewer": ROOT / "agents/validation_reviewer.md",
    }


def _bindings() -> dict:
    return {
        name: {"path": path.relative_to(ROOT).as_posix(), "sha256": file_hash(path),
               "bytes": path.stat().st_size}
        for name, path in _source_paths().items()
    }


def inspect_sources() -> dict:
    """Inspect immutable repository evidence without opening external data or U512."""
    split = _json(SCALE_ROOT / "split.json")
    folds_doc = _json(SCALE_ROOT / "folds.json")
    manifest = _json(SCALE_RUN / "meta_predictions/manifest.json")
    selection = _json(A14_RUN / "meta_selection/selection.json")
    leaders = _json(A14_RUN / "meta_selection/leaders.json")
    meta = split["memberships"]["meta"]
    folds = _fold_values(folds_doc)
    if (len(meta) != 2048 or len(folds) != 4 or any(len(fold) != 512 for fold in folds)
            or set(sum(folds, [])) != set(meta) or len(set(sum(folds, []))) != len(meta)
            or canonical_hash(meta) != "8b4f8818071aa6a851006c18df3f8a5a4f4dbec5ec307a3b5686c978ffed1fee"
            or folds_doc.get("folds_sha256") != "30def6815be923654a24c4ce70a13eec61a8c68c29e7b39f31ba93793aaff82c"):
        raise ValueError("exact Meta2048/folds binding changed")
    if (manifest.get("seq_ix") != meta or manifest.get("routing") != "predicted prefix-only"
            or set(manifest.get("files_sha256", {})) != {f"{i}.npz" for i in range(2048)}):
        raise ValueError("causal Meta route manifest changed")
    expected = (2048, SEQUENCE_LENGTH, 2)
    for path in (A10C_RUN / "oof/A10C.npy", A10L_RUN / "oof/A10L.npy",
                 SCALE_RUN / "oof/LIN.npy"):
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            if array.shape != expected or array.dtype != np.float32:
                raise ValueError(f"invalid OOF array: {path}")
        finally:
            if getattr(array, "_mmap", None) is not None:
                array._mmap.close()
    family = selection.get("families", {}).get("BLEND-RAW", {})
    if (selection.get("status") != "complete" or leaders.get("status") != "frozen"
            or family.get("crossfit", {}).get("wp_t0") != 0.4313407574839556
            or family.get("crossfit", {}).get("wp_t1") != 0.43128159423771323
            or family.get("crossfit", {}).get("wp") != 0.43131117586083445
            or family.get("final_coefficients", {}).get("weights") != [
                [0.0, 0.699999988079071, 0.30000001192092896],
                [0.10000000149011612, 0.6000000238418579, 0.30000001192092896],
            ]):
        raise ValueError("A14 global control changed")
    fold_of = {seq: fold for fold, ids in enumerate(folds) for seq in ids}
    index = {seq: row for row, seq in enumerate(meta)}
    routes, counts = {}, np.zeros((4, 4), np.int64)
    for seq in meta:
        path = SCALE_RUN / "meta_predictions" / f"{index[seq]}.npz"
        with np.load(path, allow_pickle=False) as saved:
            if int(saved["seq_ix"]) != seq:
                raise ValueError("Meta route order changed")
            route = int(saved["route"])
        if route not in range(ROUTES):
            raise ValueError("invalid predicted route")
        routes[seq] = route
        counts[fold_of[seq], route] += 1
    return {"meta": meta, "folds": folds, "routes": routes,
            "route_counts_by_fold": counts.tolist(), "bindings": _bindings()}


def recipe_contract() -> dict:
    config = _config()
    return {
        "schema": "a14_scale_blend_recipe_v1",
        "source_order": list(SOURCE_NAMES),
        "routes": list(range(ROUTES)),
        "targets": ["t0", "t1"],
        "simplex": [[float(x) for x in row] for row in SIMPLEX],
        "rho_grid": RHO_GRID.tolist(),
        "formula": config["selection"]["formula"],
        "outer_folds": 4,
        "inner_policy": config["selection"]["inner_folds"],
        "minimum_route_sequences": MIN_ROUTE_SEQUENCES,
        "rare_route_fallback": config["selection"]["rare_route_fallback"],
        "local_search": config["selection"]["local_search"],
        "max_coordinate_passes": MAX_COORDINATE_PASSES,
        "rho_selection": config["selection"]["rho_selection"],
        "metric": config["comparison_binding"]["scorer"],
        "acceptance": config["acceptance"],
        "u512": config["comparison_binding"]["u512"],
        "crossfit_limitation": "exploratory: source OOF learners across folds share residual train sets",
    }


def freeze() -> dict:
    """Write a config-side freeze only; no future evidence directory is created."""
    if FREEZE.exists():
        raise FileExistsError("freeze already exists; do not overwrite scientific history")
    inspected = inspect_sources()
    config = _config()
    if config["experiment"]["id"] != "a14_scale_blend_v1":
        raise ValueError("unexpected experiment id")
    protocol = {
        "schema": "a14_scale_blend_freeze_v1",
        "status": "frozen_pending_reviews_and_authorization",
        "task_spec": config["task_spec"],
        "recipe": recipe_contract(),
        "recipe_sha256": _digest(recipe_contract()),
        "comparison_binding": config["comparison_binding"],
        "meta_membership_sha256": canonical_hash(inspected["meta"]),
        "folds_sha256": "30def6815be923654a24c4ce70a13eec61a8c68c29e7b39f31ba93793aaff82c",
        "route_counts_by_fold": inspected["route_counts_by_fold"],
        "source_bindings": inspected["bindings"],
        "resource_budget": config["resources"],
        "permissions": config["permissions"],
        "post_freeze_run_permission": False,
        "supersedes": ({"path": SUPERSEDED_FREEZE.relative_to(ROOT).as_posix(),
                         "sha256": file_hash(SUPERSEDED_FREEZE),
                         "reason": "superseded after reproducing and repairing the exact float32 control-baseline guard; all r7 evidence remains preserved"}
                        if SUPERSEDED_FREEZE.is_file() else None),
        "created_utc": utc_now(),
    }
    write_json(FREEZE, protocol, exclusive=True)
    return {"status": protocol["status"], "freeze": FREEZE.relative_to(ROOT).as_posix(),
            "freeze_sha256": file_hash(FREEZE)}


def _verify_review(path: Path, schema: str, freeze_sha: str) -> None:
    value = _json(path)
    if (value.get("schema") != schema or not str(value.get("verdict", "")).startswith("PASS")
            or value.get("freeze_sha256") != freeze_sha):
        raise PermissionError(f"positive bound review required: {path.name}")


def _verify_freeze_envelope(*, require_reviews: bool) -> tuple[dict, str]:
    """Verify the immutable recipe envelope without opening prediction data."""
    freeze_doc = _json(FREEZE)
    freeze_sha = file_hash(FREEZE)
    if (freeze_doc.get("schema") != "a14_scale_blend_freeze_v1"
            or freeze_doc.get("status") != "frozen_pending_reviews_and_authorization"
            or freeze_doc.get("recipe_sha256") != _digest(recipe_contract())
            or freeze_doc.get("post_freeze_run_permission") is not False):
        raise PermissionError("A14 scale-blend freeze changed")
    if require_reviews:
        _verify_review(LEAKAGE_REVIEW, "a14_scale_blend_leakage_review_v1", freeze_sha)
        _verify_review(VALIDATION_REVIEW, "a14_scale_blend_validation_review_v1", freeze_sha)
    return freeze_doc, freeze_sha


def verify_frozen(*, require_authorization: bool = False) -> dict:
    freeze_doc, freeze_sha = _verify_freeze_envelope(require_reviews=True)
    inspected = inspect_sources()
    if freeze_doc.get("source_bindings") != inspected["bindings"]:
        raise PermissionError("A14 scale-blend runtime/source closure changed")
    if require_authorization:
        authorization = _json(AUTHORIZATION)
        required = {"external_train_parquet_read", "meta_target_read", "meta_scoring"}
        if (authorization.get("schema") != "a14_scale_blend_authorization_v1"
                or authorization.get("status") != "authorized"
                or authorization.get("freeze_sha256") != freeze_sha
                or set(authorization.get("permissions", {})) != required
                or not all(authorization["permissions"].values())):
            raise PermissionError("separate exact post-freeze authorization required")
    return inspected


def authorize(user_command: str) -> dict:
    """Bind a later explicit user command to the exact reviewed freeze."""
    if not isinstance(user_command, str) or not user_command.strip():
        raise ValueError("verbatim explicit post-freeze user command required")
    _, freeze_sha = _verify_freeze_envelope(require_reviews=True)
    if AUTHORIZATION.exists() or OUTPUT.exists():
        raise FileExistsError("authorization/evidence already exists; do not overwrite")
    record = {
        "schema": "a14_scale_blend_authorization_v1", "status": "authorized",
        "user_command": user_command.strip(), "freeze_sha256": freeze_sha,
        "permissions": {"external_train_parquet_read": True, "meta_target_read": True,
                        "meta_scoring": True},
        "u512": False, "new_fit": False, "screen": False, "confirm": False,
        "submission": False, "created_utc": utc_now(),
    }
    write_json(AUTHORIZATION, record, exclusive=True)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    write_json(OUTPUT / "authorization.json", record, exclusive=True)
    return {"status": "authorized", "authorization_sha256": file_hash(AUTHORIZATION),
            "output": OUTPUT.relative_to(ROOT).as_posix()}


def _pool():
    from .research_residual_ensemble_resources import ResidualEnsembleCpuPool
    return ResidualEnsembleCpuPool(RESOURCE_POLICY)


def preflight() -> dict:
    """Read admission telemetry without opening data or creating evidence."""
    admission = _pool().preflight()
    _, freeze_sha = _verify_freeze_envelope(require_reviews=False)
    host = admission.pop("host")
    return {
        "schema": "a14_scale_blend_preflight_v1",
        **admission,
        "host": {
            "host_visibility_confirmed": host["host_visibility_confirmed"],
            "logical_cpus": host["logical_cpus"],
            "ram_total_bytes": host["ram_total_bytes"],
            "ram_available_bytes": host["ram_available_bytes"],
            "disk_free_bytes": host["disk_free_bytes"],
            "gpu_available": host["gpu_available"],
            "gpu_total_bytes": host["gpu_total_bytes"],
            "gpu_free_bytes": host["gpu_free_bytes"],
        },
        "freeze_sha256": freeze_sha,
        "gpu_required": False,
        "contracts": {
            "admission_completed_before_freeze_envelope_verification": True,
            "execution_lease_precedes_prediction_or_target_source_open": True,
            "admission_rechecked_before_each_bounded_sequence": True,
            "foreign_processes_are_telemetry": True,
            "never_evict_other_workers": True,
        },
        "created_utc": utc_now(),
    }


class BlendMoments:
    """Additive weighted raw sums for one target and one predicted route."""
    def __init__(self):
        self.sw = self.sy = self.syy = 0.0
        self.sp = np.zeros(3, np.float64)
        self.syp = np.zeros(3, np.float64)
        self.spp = np.zeros((3, 3), np.float64)
        self.rows = 0
        self.sequences = 0

    def update(self, target, predictions, mask) -> None:
        y = np.asarray(target, np.float32)
        p = np.asarray(predictions, np.float32)
        selected = np.asarray(mask, np.bool_)
        if y.ndim != 1 or p.shape != (len(y), 3) or selected.shape != y.shape:
            raise ValueError("aligned target and three predictions required")
        y = np.clip(y[selected], -2, 2).astype(np.float64)
        p = np.clip(p[selected], -2, 2).astype(np.float64)
        if not (np.isfinite(y).all() and np.isfinite(p).all()):
            raise ValueError("nonfinite blend values")
        weight = np.abs(y)
        self.sw += float(weight.sum())
        self.sy += float(np.dot(weight, y))
        self.syy += float(np.dot(weight, y * y))
        self.sp += np.einsum("n,ni->i", weight, p)
        self.syp += np.einsum("n,n,ni->i", weight, y, p)
        self.spp += np.einsum("n,ni,nj->ij", weight, p, p)
        self.rows += len(y)
        self.sequences += 1

    def merge(self, other: "BlendMoments") -> "BlendMoments":
        result = BlendMoments()
        for name in ("sw", "sy", "syy", "rows", "sequences"):
            setattr(result, name, getattr(self, name) + getattr(other, name))
        for name in ("sp", "syp", "spp"):
            setattr(result, name, getattr(self, name) + getattr(other, name))
        return result


def _merge(items: Iterable[BlendMoments]) -> BlendMoments:
    result = BlendMoments()
    for item in items:
        result = result.merge(item)
    return result


def _pooled_score(stats: list[BlendMoments], weights) -> float:
    coefficient = np.asarray(weights, np.float64)
    if coefficient.shape != (ROUTES, 3) or np.any(coefficient < -1e-12) \
            or not np.allclose(coefficient.sum(axis=1), 1.0, atol=1e-7, rtol=0):
        raise ValueError("four simplex rows required")
    sw = sum(item.sw for item in stats)
    sy = sum(item.sy for item in stats)
    syy = sum(item.syy for item in stats)
    sp = sum(float(coefficient[q] @ stats[q].sp) for q in range(ROUTES))
    syp = sum(float(coefficient[q] @ stats[q].syp) for q in range(ROUTES))
    spp = sum(float(coefficient[q] @ stats[q].spp @ coefficient[q]) for q in range(ROUTES))
    covariance = syp - sy * sp / sw
    variance_y = syy - sy * sy / sw
    variance_p = spp - sp * sp / sw
    if sw <= 0 or variance_y <= 0 or variance_p <= 0:
        raise ValueError("undefined pooled route score")
    return float(np.clip(covariance / np.sqrt(variance_y * variance_p), -1, 1))


def _combine_fold_stats(fold_stats, folds: Iterable[int], target: int) -> list[BlendMoments]:
    selected = list(folds)
    return [_merge(fold_stats[fold][target][route] for fold in selected)
            for route in range(ROUTES)]


def _select_global(stats: list[BlendMoments]) -> tuple[np.ndarray, float]:
    scores = np.asarray([_pooled_score(stats, np.tile(row, (ROUTES, 1)))
                         for row in SIMPLEX], np.float64)
    index = int(np.argmax(scores))
    return np.asarray(SIMPLEX[index], np.float64), float(scores[index])


def _conditional_weights(stats: list[BlendMoments], global_weight, rho: float,
                         *, minimum_sequences: int = MIN_ROUTE_SEQUENCES) -> tuple[np.ndarray, float]:
    global_weight = np.asarray(global_weight, np.float64)
    if global_weight.shape != (3,) or rho not in RHO_GRID:
        raise ValueError("frozen global/rho required")
    weights = np.tile(global_weight, (ROUTES, 1))
    if rho == 0:
        return weights, _pooled_score(stats, weights)
    candidates = ((1.0 - rho) * global_weight[None, :]
                  + rho * np.asarray(SIMPLEX, np.float64))
    indices = np.full(ROUTES, -1, np.int64)
    for _ in range(MAX_COORDINATE_PASSES):
        changed = False
        for route in range(ROUTES):
            if stats[route].sequences < minimum_sequences:
                continue
            scores = []
            for candidate in candidates:
                trial = weights.copy()
                trial[route] = candidate
                scores.append(_pooled_score(stats, trial))
            index = int(np.argmax(np.asarray(scores, np.float64)))
            if indices[route] != index:
                changed = True
                indices[route] = index
            weights[route] = candidates[index]
        if not changed:
            break
    return weights, _pooled_score(stats, weights)


def _score_pieces(pieces: list[tuple[list[BlendMoments], np.ndarray]]) -> float:
    sw = sy = syy = sp = syp = spp = 0.0
    for route_stats, weights in pieces:
        coefficient = np.asarray(weights, np.float64)
        sw += sum(item.sw for item in route_stats)
        sy += sum(item.sy for item in route_stats)
        syy += sum(item.syy for item in route_stats)
        sp += sum(float(coefficient[q] @ route_stats[q].sp) for q in range(ROUTES))
        syp += sum(float(coefficient[q] @ route_stats[q].syp) for q in range(ROUTES))
        spp += sum(float(coefficient[q] @ route_stats[q].spp @ coefficient[q])
                   for q in range(ROUTES))
    covariance = syp - sy * sp / sw
    variance_y = syy - sy * sy / sw
    variance_p = spp - sp * sp / sw
    return float(np.clip(covariance / np.sqrt(variance_y * variance_p), -1, 1))


def _select_rho(fold_stats, train_folds: list[int], target: int) -> tuple[float, list[dict]]:
    records, scores = [], []
    for rho in RHO_GRID:
        pieces, inner = [], []
        for held in train_folds:
            fit = [fold for fold in train_folds if fold != held]
            training = _combine_fold_stats(fold_stats, fit, target)
            global_weight, _ = _select_global(training)
            weights, _ = _conditional_weights(training, global_weight, float(rho))
            held_stats = _combine_fold_stats(fold_stats, [held], target)
            pieces.append((held_stats, weights))
            inner.append({"held_fold": held, "fit_folds": fit,
                          "global_weight": global_weight.tolist(),
                          "weights": weights.tolist()})
        score = _score_pieces(pieces)
        records.append({"rho": float(rho), "score": score, "inner": inner})
        scores.append(score)
    index = int(np.argmax(np.asarray(scores, np.float64)))
    return float(RHO_GRID[index]), records


def select_nested(fold_stats) -> dict:
    """Pure deterministic nested selection from four-fold route moments."""
    outer_records = []
    for held in range(4):
        train_folds = [fold for fold in range(4) if fold != held]
        targets = []
        for target in range(TARGETS):
            rho, rho_records = _select_rho(fold_stats, train_folds, target)
            training = _combine_fold_stats(fold_stats, train_folds, target)
            global_weight, global_score = _select_global(training)
            weights, conditional_score = _conditional_weights(training, global_weight, rho)
            targets.append({"target": target, "rho": rho,
                            "global_weight": global_weight.tolist(),
                            "weights": weights.tolist(),
                            "train_global_score": global_score,
                            "train_conditional_score": conditional_score,
                            "rho_candidates": rho_records})
        outer_records.append({"held_fold": held, "train_folds": train_folds,
                              "targets": targets})
    final_targets = []
    for target in range(TARGETS):
        rho, rho_records = _select_rho(fold_stats, list(range(4)), target)
        full = _combine_fold_stats(fold_stats, range(4), target)
        global_weight, global_score = _select_global(full)
        weights, conditional_score = _conditional_weights(full, global_weight, rho)
        final_targets.append({"target": target, "rho": rho,
                              "global_weight": global_weight.tolist(),
                              "weights": weights.tolist(),
                              "train_global_score": global_score,
                              "train_conditional_score": conditional_score,
                              "rho_candidates": rho_records})
    return {"schema": "a14_scale_blend_selection_v1", "status": "selected_meta_only",
            "outer": outer_records, "final": final_targets,
            "u512_opened": False, "created_utc": utc_now()}


def _empty_fold_stats():
    return [[[BlendMoments() for _ in range(ROUTES)] for _ in range(TARGETS)]
            for _ in range(4)]


def _save_fold_stats(path: Path, fold_stats, metadata: dict) -> None:
    scalar_names = ("sw", "sy", "syy", "rows", "sequences")
    arrays = {name: np.empty((4, TARGETS, ROUTES), np.float64)
              for name in scalar_names[:3]}
    arrays.update({name: np.empty((4, TARGETS, ROUTES), np.int64)
                   for name in scalar_names[3:]})
    arrays["sp"] = np.empty((4, TARGETS, ROUTES, 3), np.float64)
    arrays["syp"] = np.empty((4, TARGETS, ROUTES, 3), np.float64)
    arrays["spp"] = np.empty((4, TARGETS, ROUTES, 3, 3), np.float64)
    for fold in range(4):
        for target in range(TARGETS):
            for route in range(ROUTES):
                item = fold_stats[fold][target][route]
                for name in scalar_names:
                    arrays[name][fold, target, route] = getattr(item, name)
                for name in ("sp", "syp", "spp"):
                    arrays[name][fold, target, route] = getattr(item, name)
    temporary = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(temporary, metadata=np.asarray(json.dumps(metadata, sort_keys=True)), **arrays)
    os.replace(temporary, path)


def _load_fold_stats(path: Path, expected: dict):
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"]))
        if metadata != expected:
            raise ValueError("route-moment checkpoint binding changed")
        arrays = {name: saved[name].copy() for name in
                  ("sw", "sy", "syy", "rows", "sequences", "sp", "syp", "spp")}
    stats = _empty_fold_stats()
    for fold in range(4):
        for target in range(TARGETS):
            for route in range(ROUTES):
                item = stats[fold][target][route]
                for name in ("sw", "sy", "syy"):
                    setattr(item, name, float(arrays[name][fold, target, route]))
                for name in ("rows", "sequences"):
                    setattr(item, name, int(arrays[name][fold, target, route]))
                for name in ("sp", "syp", "spp"):
                    setattr(item, name, arrays[name][fold, target, route].copy())
    return stats


def _checkpoint_binding(inspected: dict) -> dict:
    return {
        "schema": "a14_scale_blend_route_moments_v1",
        "freeze_sha256": file_hash(FREEZE),
        "meta_membership_sha256": canonical_hash(inspected["meta"]),
        "folds_sha256": "30def6815be923654a24c4ce70a13eec61a8c68c29e7b39f31ba93793aaff82c",
        "source_predictions": {name: inspected["bindings"][name]["sha256"]
                               for name in ("a10c_oof", "a10l_oof", "lin_oof")},
        "route_manifest_sha256": inspected["bindings"]["meta_manifest"]["sha256"],
    }


def _verified_json(path: Path, schema: str) -> dict:
    if not path.is_file():
        raise ValueError(f"required completion record missing: {path.name}")
    value = _json(path)
    if value.get("schema") != schema or value.get("status") != "complete":
        raise ValueError(f"invalid completion record: {path.name}")
    return value


def _ledger(event: str, **details) -> None:
    from .research_scale_io import Ledger
    ledger = Ledger(OUTPUT, append_existing=(OUTPUT / "ledger.jsonl").exists())
    try:
        ledger.append(event, **details)
    finally:
        ledger.close()


def run_route_moments() -> dict:
    """Read exact Meta targets once and persist route/fold sufficient moments."""
    path = OUTPUT / "route_moments.npz"
    reader, arrays = None, {}
    with _pool().acquire("residual_ensemble", "route_moments") as lease:
        inspected = verify_frozen(require_authorization=True)
        binding = _checkpoint_binding(inspected)
        complete_path = OUTPUT / "route_moments.complete.json"
        if path.exists() or complete_path.exists():
            complete = _verified_json(complete_path, "a14_scale_blend_route_moments_complete_v1")
            if (not path.is_file() or complete.get("checkpoint_sha256") != file_hash(path)
                    or complete.get("freeze_sha256") != file_hash(FREEZE)):
                raise ValueError("route-moment checkpoint/completion binding changed")
            _load_fold_stats(path, binding)
            return complete
        from . import research_catboost_residual as cat
        from .research_scale_compare import ExactReader
        cat_inspected = cat.inspect_protocol()
        reader = ExactReader(cat._reader_protocol(cat_inspected, include_confirm=False),
                             inspected["meta"])
        arrays = {
            "A10C": np.load(A10C_RUN / "oof/A10C.npy", mmap_mode="r", allow_pickle=False),
            "A10L": np.load(A10L_RUN / "oof/A10L.npy", mmap_mode="r", allow_pickle=False),
            "LIN": np.load(SCALE_RUN / "oof/LIN.npy", mmap_mode="r", allow_pickle=False),
        }
        index = {seq: row for row, seq in enumerate(inspected["meta"])}
        fold_of = {seq: fold for fold, ids in enumerate(inspected["folds"]) for seq in ids}
        manifest = _json(SCALE_RUN / "meta_predictions/manifest.json")
        stats = _empty_fold_stats()
        try:
            _ledger("stage_started", stage="route_moments", health=lease.health_snapshot())
            for offset, seq in enumerate(inspected["meta"]):
                with lease.unit():
                    row = index[seq]
                    route_path = SCALE_RUN / "meta_predictions" / f"{row}.npz"
                    if file_hash(route_path) != manifest["files_sha256"][route_path.name]:
                        raise ValueError("Meta route file changed")
                    with np.load(route_path, allow_pickle=False) as saved:
                        if int(saved["seq_ix"]) != seq:
                            raise ValueError("Meta route sequence changed")
                        route = int(saved["route"])
                    _, target, mask = reader(seq)
                    fold = fold_of[seq]
                    for target_index in range(TARGETS):
                        sources = np.column_stack([
                            arrays[name][row, :, target_index] for name in SOURCE_NAMES
                        ])
                        stats[fold][target_index][route].update(
                            target[:, target_index], sources, mask)
                if (offset + 1) % 128 == 0:
                    _ledger("route_moments_progress", sequences=offset + 1,
                            health=lease.health_snapshot())
            _save_fold_stats(path, stats, binding)
            resources = lease.check(force=True)
            result = {"schema": "a14_scale_blend_route_moments_complete_v1",
                      "status": "complete", "checkpoint_sha256": file_hash(path),
                      "freeze_sha256": file_hash(FREEZE),
                      "route_counts_by_fold": inspected["route_counts_by_fold"],
                      "resources": resources, "created_utc": utc_now()}
            write_json(complete_path, result, exclusive=True)
            _ledger("stage_completed", stage="route_moments",
                    result_sha256=file_hash(complete_path))
            return result
        finally:
            if reader is not None:
                reader.close()
            for array in arrays.values():
                if getattr(array, "_mmap", None) is not None:
                    array._mmap.close()


def run_selection() -> dict:
    complete = OUTPUT / "selection.complete.json"
    with _pool().acquire("residual_ensemble", "selection") as lease:
        inspected = verify_frozen(require_authorization=True)
        checkpoint = OUTPUT / "route_moments.npz"
        moments_complete = _verified_json(
            OUTPUT / "route_moments.complete.json",
            "a14_scale_blend_route_moments_complete_v1")
        if (moments_complete.get("checkpoint_sha256") != file_hash(checkpoint)
                or moments_complete.get("freeze_sha256") != file_hash(FREEZE)):
            raise ValueError("selection requires exact completed route moments")
        if complete.exists() or (OUTPUT / "selection.json").exists():
            value = _verified_json(complete, "a14_scale_blend_selection_complete_v1")
            selection_path = OUTPUT / "selection.json"
            if (not selection_path.is_file()
                    or value.get("selection_sha256") != file_hash(selection_path)
                    or value.get("route_moments_sha256") != file_hash(checkpoint)
                    or value.get("freeze_sha256") != file_hash(FREEZE)):
                raise ValueError("selection completion binding changed")
            return value
        stats = _load_fold_stats(checkpoint, _checkpoint_binding(inspected))
        _ledger("stage_started", stage="selection", health=lease.health_snapshot())
        selection = select_nested(stats)
        write_json(OUTPUT / "selection.json", selection, exclusive=True)
        result = {"schema": "a14_scale_blend_selection_complete_v1", "status": "complete",
                  "selection_sha256": file_hash(OUTPUT / "selection.json"),
                  "route_moments_sha256": file_hash(checkpoint),
                  "freeze_sha256": file_hash(FREEZE),
                  "resources": lease.check(force=True), "created_utc": utc_now()}
        write_json(complete, result, exclusive=True)
        _ledger("stage_completed", stage="selection", result_sha256=file_hash(complete))
        return result


def _metric_record(metric: GlobalWeightedPearson) -> dict:
    result = metric.result()
    if result["undefined_targets"]:
        raise ValueError("undefined exact replay metric")
    return result


def _save_metric_moments(path: Path, ids: list[int], moments, rows) -> None:
    path.mkdir(parents=True, exist_ok=False)
    np.savez(path / "moments.npz", seq_ix=np.asarray(ids, np.int64),
             moments=np.stack(moments), rows=np.asarray(rows, np.int64),
             names=np.asarray(MOMENT_NAMES))


def run_exact_replay() -> dict:
    """Replay nested held-fold formulas with canonical float32 arithmetic."""
    result_path = OUTPUT / "meta_result.json"
    reader, arrays = None, {}
    with _pool().acquire("residual_ensemble", "exact_replay") as lease:
        inspected = verify_frozen(require_authorization=True)
        selection_path = OUTPUT / "selection.json"
        selection_complete = _verified_json(
            OUTPUT / "selection.complete.json", "a14_scale_blend_selection_complete_v1")
        if (not selection_path.is_file()
                or selection_complete.get("selection_sha256") != file_hash(selection_path)
                or selection_complete.get("freeze_sha256") != file_hash(FREEZE)):
            raise ValueError("exact replay requires completed bound selection")
        selection = _json(selection_path)
        if selection.get("status") != "selected_meta_only" or selection.get("u512_opened") is not False:
            raise PermissionError("frozen Meta-only selection required")
        if result_path.exists():
            existing = _json(result_path)
            expected_artifacts = existing.get("artifact_sha256", {})
            if (existing.get("schema") != "a14_scale_blend_meta_result_v1"
                    or existing.get("status") not in ("accepted_meta_only", "rejected_meta")
                    or existing.get("membership_sha256") != canonical_hash(inspected["meta"])
                    or existing.get("folds_sha256") != "30def6815be923654a24c4ce70a13eec61a8c68c29e7b39f31ba93793aaff82c"
                    or existing.get("selection_sha256") != file_hash(selection_path)
                    or existing.get("freeze_sha256") != file_hash(FREEZE)
                    or existing.get("u512_opened") is not False
                    or set(expected_artifacts) != {
                        "meta_candidate/moments.npz", "meta_candidate/metrics.json",
                        "meta_control/moments.npz", "meta_control/metrics.json"}
                    or any(file_hash(OUTPUT / name) != digest
                           for name, digest in expected_artifacts.items())):
                raise ValueError("existing exact replay result binding changed")
            return existing
        from . import research_catboost_residual as cat
        from .research_scale_compare import ExactReader
        cat_inspected = cat.inspect_protocol()
        reader = ExactReader(cat._reader_protocol(cat_inspected, include_confirm=False),
                             inspected["meta"])
        arrays = {
            "A10C": np.load(A10C_RUN / "oof/A10C.npy", mmap_mode="r", allow_pickle=False),
            "A10L": np.load(A10L_RUN / "oof/A10L.npy", mmap_mode="r", allow_pickle=False),
            "LIN": np.load(SCALE_RUN / "oof/LIN.npy", mmap_mode="r", allow_pickle=False),
        }
        index = {seq: row for row, seq in enumerate(inspected["meta"])}
        fold_of = {seq: fold for fold, ids in enumerate(inspected["folds"]) for seq in ids}
        manifest = _json(SCALE_RUN / "meta_predictions/manifest.json")
        candidate, control = GlobalWeightedPearson(), GlobalWeightedPearson()
        candidate_moments, control_moments, rows = [], [], []
        try:
            _ledger("stage_started", stage="exact_replay", health=lease.health_snapshot())
            for offset, seq in enumerate(inspected["meta"]):
                with lease.unit():
                    row, fold = index[seq], fold_of[seq]
                    route_path = SCALE_RUN / "meta_predictions" / f"{row}.npz"
                    if file_hash(route_path) != manifest["files_sha256"][route_path.name]:
                        raise ValueError("Meta route file changed")
                    with np.load(route_path, allow_pickle=False) as saved:
                        route = int(saved["route"])
                        if int(saved["seq_ix"]) != seq or route not in range(ROUTES):
                            raise ValueError("Meta route changed")
                    _, target, mask = reader(seq)
                    sources = [arrays[name][row] for name in SOURCE_NAMES]
                    outer = selection["outer"][fold]
                    conditional_weights = np.asarray([
                        outer["targets"][target_index]["weights"][route]
                        for target_index in range(TARGETS)
                    ], np.float32)
                    global_weights = np.asarray([
                        outer["targets"][target_index]["global_weight"]
                        for target_index in range(TARGETS)
                    ], np.float32)
                    conditional_weights[:, 2] = np.float32(1.0) - conditional_weights[:, 0] - conditional_weights[:, 1]
                    global_weights[:, 2] = np.float32(1.0) - global_weights[:, 0] - global_weights[:, 1]
                    candidate_prediction = convex_prediction(sources, conditional_weights)
                    control_prediction = convex_prediction(sources, global_weights)
                    candidate.update(target, candidate_prediction, mask)
                    control.update(target, control_prediction, mask)
                    for prediction, saved_moments in ((candidate_prediction, candidate_moments),
                                                      (control_prediction, control_moments)):
                        metric = GlobalWeightedPearson()
                        metric.update(target, prediction, mask)
                        saved_moments.append(np.stack([getattr(metric, name) for name in MOMENT_NAMES]))
                    rows.append(int(mask.sum()))
                if (offset + 1) % 128 == 0:
                    _ledger("exact_replay_progress", sequences=offset + 1,
                            health=lease.health_snapshot())
            candidate_dir, control_dir = OUTPUT / "meta_candidate", OUTPUT / "meta_control"
            _save_metric_moments(candidate_dir, inspected["meta"], candidate_moments, rows)
            _save_metric_moments(control_dir, inspected["meta"], control_moments, rows)
            candidate_record, control_record = _metric_record(candidate), _metric_record(control)
            write_json(candidate_dir / "metrics.json", candidate_record, exclusive=True)
            write_json(control_dir / "metrics.json", control_record, exclusive=True)
            expected = _config()["comparison_binding"]
            tolerance = float(_config()["acceptance"]["baseline_replay_absolute_tolerance"])
            for name, observed in (("t0", control_record["wp_t0"]),
                                   ("t1", control_record["wp_t1"]),
                                   ("mean", control_record["wp"])):
                if abs(observed - float(expected[f"expected_control_crossfit_{name}"])) > tolerance:
                    raise ValueError("exact A14 crossfit control replay changed")
            delta = {"wp_t0": candidate_record["wp_t0"] - control_record["wp_t0"],
                     "wp_t1": candidate_record["wp_t1"] - control_record["wp_t1"],
                     "wp": candidate_record["wp"] - control_record["wp"]}
            gate = (delta["wp"] >= float(_config()["acceptance"]["minimum_crossfit_mean_delta"])
                    and delta["wp_t0"] >= float(_config()["acceptance"]["minimum_crossfit_target_delta"])
                    and delta["wp_t1"] >= float(_config()["acceptance"]["minimum_crossfit_target_delta"]))
            result = {
                "schema": "a14_scale_blend_meta_result_v1",
                "status": "accepted_meta_only" if gate else "rejected_meta",
                "development_reused": True, "independent_holdout_claim": False,
                "membership_sha256": canonical_hash(inspected["meta"]),
                "folds_sha256": "30def6815be923654a24c4ce70a13eec61a8c68c29e7b39f31ba93793aaff82c",
                "candidate": candidate_record, "control": control_record, "delta": delta,
                "paired": paired_comparison(candidate_dir, control_dir),
                "gate_passed": gate, "u512_opened": False, "new_fit_performed": False,
                "selection_sha256": file_hash(selection_path),
                "freeze_sha256": file_hash(FREEZE),
                "artifact_sha256": {
                    name: file_hash(OUTPUT / name) for name in (
                        "meta_candidate/moments.npz", "meta_candidate/metrics.json",
                        "meta_control/moments.npz", "meta_control/metrics.json")
                },
                "resources": lease.check(force=True), "created_utc": utc_now(),
            }
            write_json(result_path, result, exclusive=True)
            _ledger("stage_completed", stage="exact_replay", status=result["status"],
                    result_sha256=file_hash(result_path))
            return result
        finally:
            if reader is not None:
                reader.close()
            for array in arrays.values():
                if getattr(array, "_mmap", None) is not None:
                    array._mmap.close()

