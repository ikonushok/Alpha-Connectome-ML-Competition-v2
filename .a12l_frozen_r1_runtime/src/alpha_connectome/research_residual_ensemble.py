"""Frozen A14 residual calibration and A10C/A10L/LIN ensembles.

This module never fits a scientific model.  It replays immutable residual
boosters to recover their pre-clip corrections, selects coefficients on exact
Meta2048 OOF predictions, freezes at most two leaders, and only then evaluates
those leaders on exact U512.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import tomllib
from typing import Iterable

import numpy as np

from .data import SEQUENCE_LENGTH
from .metric import GlobalWeightedPearson
from .research import MOMENT_NAMES, canonical_hash, file_hash, paired_comparison, utc_now, write_json


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiment_residual_ensemble_v1.toml"
RESOURCE_POLICY = ROOT / "configs/experiment_residual_ensemble_resources_v1.json"
OUTPUT = ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104"
SCIENCE_PARENT = ROOT / "artifacts/runs/residual_ensemble_a14r11_20261104"
REPLAY_PARENT = ROOT / "artifacts/runs/residual_ensemble_a14r10_20261104/meta_replay"
SELECTION_PARENT = ROOT / "artifacts/runs/residual_ensemble_a14r10_20261104/meta_selection/checkpoints"
SCALE_RUN = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta"
A10C_RUN = ROOT / "artifacts/runs/residual_catboost_a10c_20261102"
A10L_RUN = ROOT / "artifacts/runs/residual_lgb_a10l_20261102_r2"
U512_RUN = ROOT / "artifacts/runs/universal_compare_u512_20261102"
U512_CONFIG = ROOT / "configs/universal_compare_u512.json"
FREEZE = OUTPUT / "freeze.json"
AUTHORIZATION = OUTPUT / "authorization.json"
LEAKAGE_REVIEW = OUTPUT / "leakage_review.json"
VALIDATION_REVIEW = OUTPUT / "validation_review.json"
ALPHAS = np.asarray([i / 20 for i in range(31)], dtype=np.float32)
SIMPLEX = tuple(
    (np.float32(i / 10), np.float32(j / 10), np.float32((10 - i - j) / 10))
    for i in range(11) for j in range(11 - i)
)
SOURCE_NAMES = ("A10C", "A10L", "LIN")


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _config() -> dict:
    return tomllib.loads(CONFIG.read_text(encoding="utf-8-sig"))


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _moments(metric: GlobalWeightedPearson) -> np.ndarray:
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES])


def _metric_from_sequence_moments(moments: np.ndarray, rows: np.ndarray) -> GlobalWeightedPearson:
    total = GlobalWeightedPearson()
    for saved, count in zip(np.asarray(moments, np.float64), np.asarray(rows, np.int64)):
        other = GlobalWeightedPearson()
        for index, name in enumerate(MOMENT_NAMES):
            setattr(other, name, saved[index].copy())
        other.rows = int(count)
        combined = total.weight + other.weight
        ratio = np.divide(other.weight, combined, out=np.zeros(2), where=combined > 0)
        factor = total.weight * ratio
        dy, dp = other.mean_y - total.mean_y, other.mean_p - total.mean_p
        total.yy += other.yy + factor * dy**2
        total.pp += other.pp + factor * dp**2
        total.yp += other.yp + factor * dy * dp
        total.mean_y += ratio * dy
        total.mean_p += ratio * dp
        total.weight = combined
        total.rows += other.rows
    return total


def alpha_prediction(baseline, correction, alpha) -> np.ndarray:
    """Exact frozen formula clip(float32(clip(G)+alpha*raw correction))."""
    base = np.asarray(baseline)
    corr = np.asarray(correction)
    coefficient = np.asarray(alpha, dtype=np.float32)
    if (base.dtype != np.float32 or corr.dtype != np.float32 or base.shape != corr.shape
            or base.ndim != 2 or base.shape[1] != 2 or coefficient.shape != (2,)
            or not np.isfinite(base).all() or not np.isfinite(corr).all()
            or np.any((coefficient < 0) | (coefficient > np.float32(1.5)) )):
        raise ValueError("invalid residual calibration inputs")
    value = np.clip(base, -2, 2) + coefficient * corr
    return np.clip(value.astype(np.float32, copy=False), -2, 2).astype(np.float32, copy=False)


def convex_prediction(predictions: Iterable[np.ndarray], weights) -> np.ndarray:
    """Target-wise convex A10C/A10L/LIN blend in frozen source order."""
    arrays = [np.asarray(value) for value in predictions]
    coefficient = np.asarray(weights, dtype=np.float32)
    if (len(arrays) != 3 or coefficient.shape != (2, 3)
            or not np.isfinite(coefficient).all() or np.any(coefficient < 0)
            or not np.array_equal(coefficient.sum(axis=1, dtype=np.float32), np.ones(2, np.float32))):
        raise ValueError("weights must be two exact float32 simplex rows")
    if (arrays[0].dtype != np.float32 or arrays[0].ndim != 2 or arrays[0].shape[1] != 2
            or any(value.dtype != np.float32 or value.shape != arrays[0].shape
                   or not np.isfinite(value).all() for value in arrays)):
        raise ValueError("three aligned finite float32 predictions required")
    result = np.empty_like(arrays[0])
    for target in (0, 1):
        sources = np.column_stack([np.clip(value[:, target], -2, 2) for value in arrays])
        result[:, target] = sources @ coefficient[target]
    return np.clip(result, -2, 2).astype(np.float32, copy=False)


class TargetStats:
    """Additive weighted raw sums for exact pooled Pearson of one target."""
    def __init__(self):
        self.values = np.zeros(6, np.float64)
        self.rows = 0

    def update(self, target, prediction, mask) -> None:
        y = np.asarray(target, np.float32)
        p = np.asarray(prediction, np.float32)
        selected = np.asarray(mask, np.bool_)
        if y.shape != p.shape or y.ndim != 1 or selected.shape != y.shape:
            raise ValueError("aligned one-target arrays required")
        y = np.clip(y[selected], -2, 2).astype(np.float64)
        p = np.clip(p[selected], -2, 2).astype(np.float64)
        if not (np.isfinite(y).all() and np.isfinite(p).all()):
            raise ValueError("nonfinite scored values")
        w = np.abs(y)
        self.values += np.asarray([
            w.sum(), np.dot(w, y), np.dot(w, p), np.dot(w, y * y),
            np.dot(w, p * p), np.dot(w, y * p),
        ])
        self.rows += len(y)

    def merge(self, other: "TargetStats") -> "TargetStats":
        result = TargetStats()
        result.values = self.values + other.values
        result.rows = self.rows + other.rows
        return result

    def score(self) -> float:
        sw, sy, sp, syy, spp, syp = self.values
        if sw <= 0 or self.rows <= 0:
            return float("nan")
        cov = syp - sy * sp / sw
        vy = syy - sy * sy / sw
        vp = spp - sp * sp / sw
        return float(cov / np.sqrt(vy * vp)) if vy > 0 and vp > 0 else float("nan")


class GridStats:
    """Canonical centered moments for many one-target candidates at once."""
    def __init__(self, candidates: int):
        if candidates <= 0:
            raise ValueError("positive candidate count required")
        self.candidates = int(candidates)
        self.weight = 0.0
        self.mean_y = 0.0
        self.mean_p = np.zeros(candidates, np.float64)
        self.yy = 0.0
        self.pp = np.zeros(candidates, np.float64)
        self.yp = np.zeros(candidates, np.float64)
        self.rows = 0

    def update(self, target, predictions, mask) -> None:
        y = np.asarray(target, np.float32)
        p = np.asarray(predictions, np.float32)
        selected = np.asarray(mask, np.bool_)
        if y.ndim != 1 or p.shape != (len(y), self.candidates) or selected.shape != y.shape:
            raise ValueError("aligned target/candidate grid required")
        y = np.clip(y[selected], -2, 2).astype(np.float64)
        p = np.clip(p[selected], -2, 2).astype(np.float64)
        if not (np.isfinite(y).all() and np.isfinite(p).all()):
            raise ValueError("nonfinite grid values")
        self.rows += len(y)
        if not len(y):
            return
        w = np.abs(y)
        chunk_weight = float(w.sum())
        reference = int(np.argmax(w > 0))
        mean_y = y[reference] + (w * (y - y[reference])).sum() / chunk_weight
        mean_p = p[reference] + (w[:, None] * (p - p[reference])).sum(axis=0) / chunk_weight
        dy, dp = y - mean_y, p - mean_p
        total = self.weight + chunk_weight
        ratio = chunk_weight / total
        factor = self.weight * ratio
        delta_y, delta_p = mean_y - self.mean_y, mean_p - self.mean_p
        self.yy += float((w * dy * dy).sum()) + factor * delta_y**2
        self.pp += (w[:, None] * dp * dp).sum(axis=0) + factor * delta_p**2
        self.yp += (w[:, None] * dy[:, None] * dp).sum(axis=0) + factor * delta_y * delta_p
        self.mean_y += ratio * delta_y
        self.mean_p += ratio * delta_p
        self.weight = total

    def merge(self, other: "GridStats") -> "GridStats":
        if self.candidates != other.candidates:
            raise ValueError("candidate grids differ")
        result = GridStats(self.candidates)
        total = self.weight + other.weight
        ratio = other.weight / total if total else 0.0
        factor = self.weight * ratio
        dy, dp = other.mean_y - self.mean_y, other.mean_p - self.mean_p
        result.weight = total
        result.mean_y = self.mean_y + ratio * dy
        result.mean_p = self.mean_p + ratio * dp
        result.yy = self.yy + other.yy + factor * dy**2
        result.pp = self.pp + other.pp + factor * dp**2
        result.yp = self.yp + other.yp + factor * dy * dp
        result.rows = self.rows + other.rows
        return result

    def scores(self) -> np.ndarray:
        sy = np.sqrt(max(self.yy, 0.0) / self.weight) if self.weight else 0.0
        sp = np.sqrt(np.maximum(self.pp, 0.0) / self.weight) if self.weight else np.zeros_like(self.pp)
        result = np.zeros(self.candidates, np.float64)
        defined = (self.weight >= 1e-8) & (sy > 1e-8) & (sp > 1e-8)
        result[defined] = (self.yp[defined] / self.weight) / (sy * sp[defined])
        return np.clip(result, -1, 1)


class BlendStats:
    """Additive sufficient statistics for any convex blend of three sources."""
    def __init__(self):
        self.sw = 0.0
        self.sy = 0.0
        self.syy = 0.0
        self.sp = np.zeros(3, np.float64)
        self.syp = np.zeros(3, np.float64)
        self.spp = np.zeros((3, 3), np.float64)
        self.rows = 0

    def update(self, target, predictions, mask) -> None:
        y = np.asarray(target, np.float32)
        p = np.asarray(predictions, np.float32)
        selected = np.asarray(mask, np.bool_)
        if y.ndim != 1 or p.shape != (len(y), 3) or selected.shape != y.shape:
            raise ValueError("aligned target and three sources required")
        y = np.clip(y[selected], -2, 2).astype(np.float64)
        p = np.clip(p[selected], -2, 2).astype(np.float64)
        if not (np.isfinite(y).all() and np.isfinite(p).all()):
            raise ValueError("nonfinite blend inputs")
        w = np.abs(y)
        self.sw += float(w.sum())
        self.sy += float(np.dot(w, y))
        self.syy += float(np.dot(w, y * y))
        self.sp += np.einsum("n,ni->i", w, p)
        self.syp += np.einsum("n,n,ni->i", w, y, p)
        self.spp += np.einsum("n,ni,nj->ij", w, p, p)
        self.rows += len(y)

    def merge(self, other: "BlendStats") -> "BlendStats":
        result = BlendStats()
        for name in ("sw", "sy", "syy", "rows"):
            setattr(result, name, getattr(self, name) + getattr(other, name))
        for name in ("sp", "syp", "spp"):
            setattr(result, name, getattr(self, name) + getattr(other, name))
        return result

    def score(self, weights) -> float:
        w = np.asarray(weights, np.float64)
        if w.shape != (3,) or np.any(w < 0) or not np.isclose(w.sum(), 1, atol=0, rtol=1e-7):
            raise ValueError("one simplex row required")
        sp = float(w @ self.sp)
        syp = float(w @ self.syp)
        spp = float(w @ self.spp @ w)
        cov = syp - self.sy * sp / self.sw
        vy = self.syy - self.sy * self.sy / self.sw
        vp = spp - sp * sp / self.sw
        return float(cov / np.sqrt(vy * vp)) if self.sw > 0 and vy > 0 and vp > 0 else float("nan")


def select_alpha(stats: list[TargetStats]) -> tuple[float, float]:
    if len(stats) != len(ALPHAS):
        raise ValueError("frozen alpha grid required")
    scores = np.asarray([item.score() for item in stats], np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("undefined alpha score")
    index = int(np.argmax(scores))  # ascending grid: exact ties choose smaller alpha
    return float(ALPHAS[index]), float(scores[index])


def select_simplex(stats: BlendStats) -> tuple[list[float], float]:
    scores = np.asarray([stats.score(weights) for weights in SIMPLEX], np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("undefined simplex score")
    index = int(np.argmax(scores))  # enumeration starts at pure LIN
    return [float(value) for value in SIMPLEX[index]], float(scores[index])


def _merge(items):
    iterator = iter(items)
    result = next(iterator)
    for item in iterator:
        result = result.merge(item)
    return result


def _completed_attempt(directory: Path) -> Path:
    record = _json(Path(directory) / "complete.json")
    attempt = Path(directory) / record["attempt"]
    if record.get("status") != "complete" or not attempt.is_dir():
        raise ValueError(f"completed attempt unavailable: {directory}")
    return attempt


def _source_bindings() -> dict:
    files = {
        "meta_split": ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/split.json",
        "meta_folds": ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/folds.json",
        "meta_manifest": SCALE_RUN / "meta_predictions/manifest.json",
        "scaler": SCALE_RUN / "scaler.npz",
        "a10c_oof": A10C_RUN / "oof/A10C.npy",
        "a10l_oof": A10L_RUN / "oof/A10L.npy",
        "lin_oof": SCALE_RUN / "oof/LIN.npy",
        "u512": U512_CONFIG,
        "metric": ROOT / "src/alpha_connectome/metric.py",
        "a10c_protocol": A10C_RUN / "protocol.json",
        "a10l_protocol": A10L_RUN / "protocol.json",
        "a10c_config": ROOT / "configs/experiment_catboost_residual_v1.toml",
        "a10l_config": ROOT / "configs/experiment_lgb_residual_v1.toml",
        "a10c_freeze": ROOT / "configs/experiment_catboost_residual_v1.r13.freeze.json",
        "a10c_authorization": ROOT / "configs/experiment_catboost_residual_v1.r13.authorization.json",
        "a10c_continuation_r12": A10C_RUN / "continuation_r12.json",
        "a10c_continuation_r13": A10C_RUN / "continuation_r13.json",
        "a10l_freeze": ROOT / "configs/experiment_lgb_residual_v1.r2.freeze.json",
        "a10l_authorization": ROOT / "configs/experiment_lgb_residual_v1.r2.authorization.json",
        "replay_parent_complete": REPLAY_PARENT / "complete.json",
        "replay_parent_G": REPLAY_PARENT / "G.npy",
        "replay_parent_A10C": REPLAY_PARENT / "raw_A10C.npy",
        "replay_parent_A10L": REPLAY_PARENT / "raw_A10L.npy",
        "a10c_manifest": A10C_RUN / "manifest.json",
        "a10l_manifest": A10L_RUN / "manifest.json",
        "a10c_oof_result": A10C_RUN / "oof/result.json",
        "a10l_oof_result": A10L_RUN / "oof/result.json",
        "a10c_u512_result": A10C_RUN / "benchmark/attempt_001/result.json",
        "a10l_u512_result": A10L_RUN / "benchmark/attempt_001/result.json",
        "implementation_catboost": ROOT / "src/alpha_connectome/research_catboost_residual.py",
        "implementation_lgb": ROOT / "src/alpha_connectome/research_lgb_residual.py",
        "implementation_residual": ROOT / "src/alpha_connectome/research_residual.py",
        "implementation_meta_view": ROOT / "src/alpha_connectome/research_scale_experiment.py",
        "implementation_resources": ROOT / "src/alpha_connectome/research_residual_ensemble_resources.py",
        "runtime_cli": ROOT / "scripts/prepare_residual_ensemble.py",
        "runtime_research": ROOT / "src/alpha_connectome/research.py",
        "runtime_data": ROOT / "src/alpha_connectome/data.py",
        "runtime_scale_io": ROOT / "src/alpha_connectome/research_scale_io.py",
        "runtime_scale_compare": ROOT / "src/alpha_connectome/research_scale_compare.py",
        "runtime_scale": ROOT / "src/alpha_connectome/research_scale.py",
        "runtime_parallel": ROOT / "src/alpha_connectome/research_parallel.py",
        "runtime_queue_resources": ROOT / "src/alpha_connectome/research_queue_resources.py",
        "runtime_catboost_resources": ROOT / "src/alpha_connectome/research_catboost_resources.py",
        "runtime_finetune_resources": ROOT / "src/alpha_connectome/research_finetune_resources.py",
        "runtime_scale_resources": ROOT / "src/alpha_connectome/research_scale_resources.py",
        "runtime_features": ROOT / "src/alpha_connectome/features.py",
        "runtime_paths": ROOT / "src/alpha_connectome/paths.py",
        "runtime_gru": ROOT / "src/alpha_connectome/research_gru.py",
        "runtime_native_gru_source": ROOT / "src/alpha_connectome/native_gru.cpp",
        "runtime_native_gru_builder": ROOT / "scripts/build_research_gru.py",
        "runtime_native_gru_dll": ROOT / "artifacts/runs/research_20261101/W1-GRU/native/research_gru.dll",
        "runtime_native_gru_build": ROOT / "artifacts/runs/research_20261101/W1-GRU/native/research_gru.build.json",
        "policy_parallel_v1": ROOT / "configs/parallel_workers_v1.json",
        "policy_parallel_v2": ROOT / "configs/parallel_queue_v2.json",
        "policy_catboost": ROOT / "configs/experiment_catboost_resources_v1.json",
        "policy_finetune": ROOT / "configs/experiment_finetune_resources_v1.json",
        "freeze_parallel_v2": ROOT / "configs/parallel_queue_v2.r3.freeze.json",
        "freeze_catboost_resources": ROOT / "configs/experiment_catboost_resources_v1.r12.freeze.json",
        "freeze_finetune_resources_r11": ROOT / "configs/experiment_finetune_resources_v1.r11.freeze.json",
        "freeze_finetune_resources_r12": ROOT / "configs/experiment_finetune_resources_v1.r12.freeze.json",
        "freeze_finetune_resources_r13": ROOT / "configs/experiment_finetune_resources_v1.r13.freeze.json",
        "freeze_parallel_a05p": ROOT / "configs/parallel_workers_a05p_v1.freeze.json",
        "lin_u512_provenance": U512_RUN / "five_plus_two_lin/provenance.json",
        "lin_u512_metrics": U512_RUN / "five_plus_two_lin/metrics.json",
        "lin_u512_moments": U512_RUN / "five_plus_two_lin/moments.npz",
        "control_u512_provenance": U512_RUN / "control_lgb_gru17/provenance.json",
        "control_u512_metrics": U512_RUN / "control_lgb_gru17/metrics.json",
        "control_u512_moments": U512_RUN / "control_lgb_gru17/moments.npz",
    }
    for fold in range(4):
        files[f"selection_parent_pass1_fold{fold}"] = SELECTION_PARENT / f"pass1_fold{fold}.npz"
    files.update({
        "science_parent_selection": SCIENCE_PARENT / "meta_selection/selection.json",
        "science_parent_leaders": SCIENCE_PARENT / "meta_selection/leaders.json",
        "science_parent_selection_complete": SCIENCE_PARENT / "meta_selection/complete.json",
        "science_parent_u512_result": SCIENCE_PARENT / "u512/result.json",
        "science_parent_u512_complete": SCIENCE_PARENT / "u512/complete.json",
        "science_parent_cal_metrics": SCIENCE_PARENT / "u512/CAL-L/metrics.json",
        "science_parent_cal_moments": SCIENCE_PARENT / "u512/CAL-L/moments.npz",
        "science_parent_cal_predictions": SCIENCE_PARENT / "u512/CAL-L/predictions.npy",
        "science_parent_blend_metrics": SCIENCE_PARENT / "u512/BLEND-RAW/metrics.json",
        "science_parent_blend_moments": SCIENCE_PARENT / "u512/BLEND-RAW/moments.npz",
        "science_parent_blend_predictions": SCIENCE_PARENT / "u512/BLEND-RAW/predictions.npy",
    })
    for fold in range(4):
        c_root = A10C_RUN / f"oof/fold{fold}/A10C"
        l_root = A10L_RUN / f"oof/fold{fold}/A10L"
        c_attempt, l_attempt = _completed_attempt(c_root), _completed_attempt(l_root)
        files[f"a10c_fold{fold}_complete"] = c_root / "complete.json"
        files[f"a10l_fold{fold}_complete"] = l_root / "complete.json"
        for target in range(2):
            files[f"a10c_fold{fold}_t{target}"] = c_attempt / f"t{target}.cbm"
            files[f"a10l_fold{fold}_t{target}"] = l_attempt / f"t{target}.txt"
    c_final_root, l_final_root = A10C_RUN / "final/A10C", A10L_RUN / "final/A10L"
    c_final, l_final = _completed_attempt(c_final_root), _completed_attempt(l_final_root)
    files["a10c_final_complete"] = c_final_root / "complete.json"
    files["a10l_final_complete"] = l_final_root / "complete.json"
    for target in range(2):
        files[f"a10c_final_t{target}"] = c_final / f"t{target}.cbm"
        files[f"a10l_final_t{target}"] = l_final / f"t{target}.txt"
    bindings = {name: {"path": path.relative_to(ROOT).as_posix(), "sha256": file_hash(path),
                       "bytes": path.stat().st_size} for name, path in files.items()}
    # U512 values remain unopened until leaders are immutable. Expected hashes come
    # from already-published parent manifests/provenance, not from these arrays.
    deferred = {
        "a10c_u512": (A10C_RUN / "benchmark/attempt_001/A10C/predictions.npy",
                       "3aeff59c49955e7599e38c58ef7aee80ef547f95678fc7ea5913996c05974260", 81920128),
        "a10l_u512": (A10L_RUN / "benchmark/attempt_001/A10L/predictions.npy",
                       "2cd29b8484fcca0adb1e09245e213db3b12a92d9539686a2aba9911dea67fca4", 81920128),
        "lin_u512": (U512_RUN / "five_plus_two_lin/predictions.npy",
                      "95f5133730db76ef231026d34418265a680fa072fe8d215a7eeffe51aa1d8925", 81920128),
    }
    bindings.update({name: {"path": path.relative_to(ROOT).as_posix(), "expected_sha256": digest,
                            "expected_bytes": size, "verification": "deferred_until_after_leaders"}
                     for name, (path, digest, size) in deferred.items()})
    return bindings


def inspect_sources() -> dict:
    """Fail closed before freeze or computation; no external Parquet is opened."""
    split = _json(ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/split.json")
    folds = _json(ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/folds.json")
    manifest = _json(SCALE_RUN / "meta_predictions/manifest.json")
    u512 = _json(U512_CONFIG)
    meta = split["memberships"]["meta"]
    fold_values = (folds["folds"] if isinstance(folds["folds"], list)
                   else [folds["folds"][str(index)] for index in range(4)])
    if (len(meta) != 2048 or manifest["seq_ix"] != meta or len(fold_values) != 4
            or any(len(value) != 512 for value in fold_values)
            or set(seq for value in fold_values for seq in value) != set(meta)
            or sum(len(value) for value in fold_values) != len(meta)
            or folds.get("folds_sha256") != "30def6815be923654a24c4ce70a13eec61a8c68c29e7b39f31ba93793aaff82c"):
        raise ValueError("Meta order/folds changed")
    expected = (len(meta), SEQUENCE_LENGTH, 2)
    for path in (A10C_RUN / "oof/A10C.npy", A10L_RUN / "oof/A10L.npy", SCALE_RUN / "oof/LIN.npy"):
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            if array.shape != expected or array.dtype != np.float32:
                raise ValueError(f"invalid OOF array: {path}")
        finally:
            if getattr(array, "_mmap", None) is not None:
                array._mmap.close()
    if (u512["membership_sha256"] != "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
            or u512["sequence_count"] != 512 or u512["processed_rows"] != 10_240_000
            or u512["scored_rows"] != 10_189_312 or not u512["development_reused"]):
        raise ValueError("U512 binding changed")
    for name in ("pilot_base", "scale_base_meta_screen"):
        audit = u512["disjointness_audit"][name]
        if audit.get("overlap_count") != 0 or audit.get("compatible") is not True:
            raise ValueError(f"U512 disjointness changed: {name}")
    if set(meta) & set(u512["ordered_seq_ix"]):
        raise ValueError("Meta overlaps U512")
    return {"meta": meta, "folds": fold_values, "u512": u512["ordered_seq_ix"],
            "bindings": _source_bindings()}


def recipe_contract() -> dict:
    return {
        "schema": "residual_ensemble_recipe_v1",
        "families": {
            "CAL-C": "clip(clip(G)+alpha_C[k]*raw_C[k])",
            "CAL-L": "clip(clip(G)+alpha_L[k]*raw_L[k])",
            "BLEND-RAW": "w_C[k]*A10C[k]+w_L[k]*A10L[k]+w_LIN[k]*LIN[k]",
            "BLEND-CAL": "simplex blend of independently calibrated C/L and LIN",
        },
        "alpha_grid": [float(value) for value in ALPHAS],
        "simplex_step": 0.1,
        "simplex_count": len(SIMPLEX),
        "source_order": list(SOURCE_NAMES),
        "float_contract": "float32 sources/arithmetic/output; final clip[-2,2]",
        "selection": {
            "outer_folds": 4,
            "per_fold": "select only on other three folds, score on held fold",
            "final": "select on full ordered Meta2048",
            "standalone_leader": "higher cross-fitted mean of CAL-C/CAL-L; exact tie CAL-C",
            "ensemble_leader": "higher cross-fitted mean of BLEND-RAW/BLEND-CAL; exact tie BLEND-RAW",
            "leaders": 2,
            "dedup": "canonical formulas and exact float32 coefficients; omit identical predictions",
            "u512": "leaders.json frozen before any U512 target/prediction value read",
        },
        "metric": "canonical pooled Global WP; need_prediction; float32; clip[-2,2]; abs(clipped target)",
        "crossfit_limitation": "exploratory: OOF residual learners across folds share residual train sets",
        "resume": "fold checkpoints for replay/pass1 and context-by-fold checkpoints for pass2; U512 blocks",
        "coordination": "each bounded sequence executes while all shared admission locks are held",
    }


def prepare() -> dict:
    """Create the single evidence root and immutable pre-compute freeze."""
    inspected = inspect_sources()
    config = _config()
    if config["experiment"]["id"] != "residual_ensemble_v1":
        raise ValueError("unexpected experiment config")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    protocol = {
        "schema": "residual_ensemble_protocol_v1", "status": "frozen",
        "task_spec": config["task_spec"], "recipe": recipe_contract(),
        "recipe_sha256": _digest(recipe_contract()), "source_bindings": inspected["bindings"],
        "meta_membership_sha256": canonical_hash(inspected["meta"]),
            "folds_sha256": "30def6815be923654a24c4ce70a13eec61a8c68c29e7b39f31ba93793aaff82c",
        "u512_membership_sha256": canonical_hash(inspected["u512"]),
        "comparison_control": {"recipe": "LightGBM + GRU17, 50/50",
                               "wp": 0.41323955166275517},
        "permissions": config["permissions"], "created_utc": utc_now(),
    }
    write_json(OUTPUT / "protocol.json", protocol, exclusive=True)
    freeze = {"schema": "residual_ensemble_freeze_v1", "status": "frozen",
              "protocol_sha256": file_hash(OUTPUT / "protocol.json"),
              "config_sha256": file_hash(CONFIG), "implementation_sha256": file_hash(__file__),
              "resource_policy_sha256": file_hash(RESOURCE_POLICY), "created_utc": utc_now()}
    write_json(FREEZE, freeze, exclusive=True)
    write_json(AUTHORIZATION, {"schema": "residual_ensemble_authorization_v1",
               "status": "authorized", "user_command": config["experiment"]["user_command"],
               "scope": config["permissions"], "freeze_sha256": file_hash(FREEZE),
               "created_utc": utc_now()}, exclusive=True)
    return {"status": "frozen", "output": OUTPUT.relative_to(ROOT).as_posix(),
            "freeze_sha256": file_hash(FREEZE)}


def _verify_ready() -> dict:
    inspected = inspect_sources()
    protocol = _json(OUTPUT / "protocol.json")
    freeze = _json(FREEZE)
    authorization = _json(AUTHORIZATION)
    if (protocol.get("status") != "frozen" or freeze.get("status") != "frozen"
            or freeze.get("protocol_sha256") != file_hash(OUTPUT / "protocol.json")
            or freeze.get("config_sha256") != file_hash(CONFIG)
            or freeze.get("implementation_sha256") != file_hash(__file__)
            or freeze.get("resource_policy_sha256") != file_hash(RESOURCE_POLICY)
            or authorization.get("status") != "authorized"
            or authorization.get("freeze_sha256") != file_hash(FREEZE)):
        raise PermissionError("freeze/authorization changed")
    for path, schema in ((LEAKAGE_REVIEW, "residual_ensemble_leakage_review_v1"),
                         (VALIDATION_REVIEW, "residual_ensemble_validation_review_v1")):
        review = _json(path)
        if review.get("schema") != schema or not str(review.get("verdict", "")).startswith("PASS") \
                or review.get("freeze_sha256") != file_hash(FREEZE):
            raise PermissionError("positive task-specific reviews required")
    current = _source_bindings()
    if protocol["source_bindings"] != current:
        raise ValueError("bound source artifact changed")
    return inspected


def _verify_deferred_u512(protocol: dict) -> None:
    for name in ("a10c_u512", "a10l_u512", "lin_u512"):
        binding = protocol["source_bindings"][name]
        path = ROOT / binding["path"]
        if (not path.is_file() or path.stat().st_size != binding["expected_bytes"]
                or file_hash(path) != binding["expected_sha256"]):
            raise ValueError(f"deferred U512 source changed: {name}")


def _pool():
    from .research_residual_ensemble_resources import ResidualEnsembleCpuPool
    return ResidualEnsembleCpuPool(RESOURCE_POLICY)


def preflight() -> dict:
    """Verify the frozen task and expose host-visible admission telemetry."""
    _verify_ready()
    result = {
        "schema": "residual_ensemble_preflight_v1",
        **_pool().preflight(),
        "created_utc": utc_now(),
    }
    path = OUTPUT / "preflight.json"
    if path.is_file():
        existing = _json(path)
        if existing.get("status") == "admissible":
            return existing
        raise ValueError("invalid existing preflight")
    write_json(path, result, exclusive=True)
    _ledger("preflight_completed", report_sha256=file_hash(path), host=result["host"])
    return result


def _ledger(event: str, **details) -> None:
    from .research_scale_io import Ledger
    ledger = Ledger(OUTPUT, append_existing=(OUTPUT / "ledger.jsonl").exists())
    try:
        ledger.append(event, **details)
    finally:
        ledger.close()


def _grid_for_alpha(base: np.ndarray, correction: np.ndarray, target: int) -> np.ndarray:
    values = np.clip(base[:, target, None] + correction[:, target, None] * ALPHAS[None, :], -2, 2)
    return values.astype(np.float32, copy=False)


def _grid_for_simplex(sources: np.ndarray) -> np.ndarray:
    source = np.clip(np.asarray(sources, np.float32), -2, 2)
    # GEMV per candidate is the exact arithmetic path used by final inference.
    values = np.column_stack([source @ np.asarray(weights, np.float32) for weights in SIMPLEX])
    return np.clip(values, -2, 2).astype(np.float32, copy=False)


def _array_digest(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode())
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _save_grid_checkpoint(path: Path, binding: dict, stats: dict[str, GridStats]) -> None:
    payload = {"metadata": np.asarray(json.dumps({"schema": "grid_checkpoint_v1",
                                                    "binding": binding,
                                                    "candidates": {key: value.candidates
                                                                   for key, value in stats.items()}},
                                                   sort_keys=True, separators=(",", ":")))}
    for key, value in stats.items():
        payload.update({f"{key}_weight": np.asarray(value.weight),
                        f"{key}_mean_y": np.asarray(value.mean_y),
                        f"{key}_mean_p": value.mean_p,
                        f"{key}_yy": np.asarray(value.yy),
                        f"{key}_pp": value.pp,
                        f"{key}_yp": value.yp,
                        f"{key}_rows": np.asarray(value.rows, np.int64)})
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **payload)
    os.replace(temporary, path)


def _load_grid_checkpoint(path: Path, binding: dict,
                          candidates: dict[str, int]) -> dict[str, GridStats]:
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"].item()))
        if (metadata.get("schema") != "grid_checkpoint_v1"
                or metadata.get("binding") != binding
                or metadata.get("candidates") != candidates):
            raise ValueError(f"checkpoint binding changed: {path}")
        result = {}
        for key, count in candidates.items():
            value = GridStats(count)
            value.weight = float(saved[f"{key}_weight"])
            value.mean_y = float(saved[f"{key}_mean_y"])
            value.mean_p = saved[f"{key}_mean_p"].astype(np.float64, copy=True)
            value.yy = float(saved[f"{key}_yy"])
            value.pp = saved[f"{key}_pp"].astype(np.float64, copy=True)
            value.yp = saved[f"{key}_yp"].astype(np.float64, copy=True)
            value.rows = int(saved[f"{key}_rows"])
            result[key] = value
    return result


def _select_grid(stats: GridStats, values: np.ndarray) -> tuple[int, float]:
    scores = stats.scores()
    if len(scores) != len(values) or not np.isfinite(scores).all():
        raise ValueError("invalid frozen grid scores")
    index = int(np.argmax(scores))
    return index, float(scores[index])


def _take(stats: GridStats, index: int) -> GridStats:
    if not 0 <= index < stats.candidates:
        raise IndexError(index)
    result = GridStats(1)
    result.weight, result.mean_y, result.yy, result.rows = (
        stats.weight, stats.mean_y, stats.yy, stats.rows)
    result.mean_p[0] = stats.mean_p[index]
    result.pp[0] = stats.pp[index]
    result.yp[0] = stats.yp[index]
    return result


def _score_selected(fold_stats: list[GridStats], indices: list[int]) -> float:
    if len(fold_stats) != 4 or len(indices) != 4:
        raise ValueError("four fold selections required")
    return float(_merge([_take(stats, index) for stats, index in zip(fold_stats, indices)]).scores()[0])


def run_meta_replay() -> dict:
    """Replay fold boosters and persist raw corrections before any alpha search."""
    inspected = _verify_ready()
    output = OUTPUT / "meta_replay"
    complete = output / "complete.json"
    if complete.is_file():
        return _json(complete)
    # PyTorch must initialize before CatBoost/LightGBM on Windows; the reverse
    # order makes c10.dll initialization fail (proven by import-only probes).
    import torch  # noqa: F401
    import catboost as cb
    import lightgbm as lgb
    from . import research_catboost_residual as cat
    from . import research_lgb_residual as lgb_res
    from .research_scale_compare import ExactReader
    from .research_scale_experiment import MetaView, SequenceView

    # A14 has direct replay authority and binds the completed parent evidence.
    # Parent verify_authorization also revalidates its obsolete resource budget;
    # inspect_protocol supplies scientific membership/source/gate without
    # treating a completed model's old admission envelope as a new-run gate.
    cat_inspected, lgb_inspected = cat.inspect_protocol(), lgb_res.inspect_protocol()
    if (cat_inspected["memberships"]["meta"] != inspected["meta"]
            or lgb_inspected["memberships"]["meta"] != inspected["meta"]
            or cat_inspected["folds"] != inspected["folds"]
            or lgb_inspected["folds"] != inspected["folds"]):
        raise ValueError("source experiment Meta binding differs")
    output.mkdir(exist_ok=True)
    with _pool().acquire("residual_ensemble", "meta_replay") as lease:
        _ledger("stage_started", stage="meta_replay", health=lease.health_snapshot())
        reader = ExactReader(cat._reader_protocol(cat_inspected, include_confirm=False), inspected["meta"])
        try:
            with np.load(SCALE_RUN / "scaler.npz", allow_pickle=False) as saved:
                scaler = (saved["mean"].copy(), saved["scale"].copy())
            # Every get() is already inside lease.unit(), which holds all locks.
            scaled = SequenceView(reader, inspected["meta"], scaler=scaler, check=lambda: None)
            view = MetaView(scaled, SCALE_RUN / "meta_predictions", inspected["meta"], inspected["meta"])
            shape = (len(inspected["meta"]), SEQUENCE_LENGTH, 2)
            paths = {name: output / f"{name}.npy" for name in ("G", "raw_A10C", "raw_A10L")}
            existing = [path.is_file() for path in paths.values()]
            if any(existing) and not all(existing):
                raise ValueError("partial replay array set")
            mode = "r+" if all(existing) else "w+"
            mappings = {name: np.lib.format.open_memmap(path, mode=mode, dtype=np.float32, shape=shape)
                        for name, path in paths.items()}
            if any(value.shape != shape or value.dtype != np.float32 for value in mappings.values()):
                raise ValueError("replay array shape/dtype changed")
            saved_c = np.load(A10C_RUN / "oof/A10C.npy", mmap_mode="r", allow_pickle=False)
            saved_l = np.load(A10L_RUN / "oof/A10L.npy", mmap_mode="r", allow_pickle=False)
            index = {seq: position for position, seq in enumerate(inspected["meta"])}
            try:
                for fold, held in enumerate(inspected["folds"]):
                    rows = np.asarray([index[seq] for seq in held], np.int64)
                    checkpoint = output / f"fold{fold}.checkpoint.json"
                    if checkpoint.is_file():
                        saved = _json(checkpoint)
                        expected = {name: _array_digest(mapping[rows])
                                    for name, mapping in mappings.items()}
                        if (saved.get("schema") != "residual_raw_fold_checkpoint_v1"
                                or saved.get("fold") != fold
                                or saved.get("membership_sha256") != canonical_hash(held)
                                or saved.get("arrays_sha256") != expected):
                            raise ValueError(f"invalid replay fold checkpoint: {fold}")
                        _ledger("meta_replay_fold_reused", fold=fold)
                        continue
                    pair_c = cat.load_pair(cb, _completed_attempt(
                        A10C_RUN / f"oof/fold{fold}/A10C"), "A10C")
                    pair_l = lgb_res.load_pair(lgb, _completed_attempt(
                        A10L_RUN / f"oof/fold{fold}/A10L"), "A10L")
                    for seq in held:
                        with lease.unit():
                            row = index[seq]
                            values, _, _ = view.get(seq)
                            base = np.ascontiguousarray(np.clip(values[:, 116:118], -2, 2), dtype=np.float32)
                            corr_c = pair_c.predict(values, num_threads=4)
                            corr_l = pair_l.predict(values, num_threads=4)
                            if not np.array_equal(alpha_prediction(base, corr_c, [1, 1]), saved_c[row]):
                                raise ValueError("A10C raw replay does not reproduce saved OOF")
                            if not np.array_equal(alpha_prediction(base, corr_l, [1, 1]), saved_l[row]):
                                raise ValueError("A10L raw replay does not reproduce saved OOF")
                            mappings["G"][row] = base
                            mappings["raw_A10C"][row] = corr_c
                            mappings["raw_A10L"][row] = corr_l
                    for mapping in mappings.values():
                        mapping.flush()
                    write_json(checkpoint, {
                        "schema": "residual_raw_fold_checkpoint_v1", "fold": fold,
                        "membership_sha256": canonical_hash(held),
                        "arrays_sha256": {name: _array_digest(mapping[rows])
                                          for name, mapping in mappings.items()},
                        "created_utc": utc_now(),
                    }, exclusive=True)
                    _ledger("meta_replay_fold_complete", fold=fold, health=lease.health_snapshot())
            finally:
                for mapping in mappings.values():
                    mapping.flush()
                    if getattr(mapping, "_mmap", None) is not None:
                        mapping._mmap.close()
                for mapping in (saved_c, saved_l):
                    if getattr(mapping, "_mmap", None) is not None:
                        mapping._mmap.close()
            result = {"schema": "residual_raw_replay_v1", "status": "complete",
                      "membership_sha256": canonical_hash(inspected["meta"]),
                      "folds_sha256": "30def6815be923654a24c4ce70a13eec61a8c68c29e7b39f31ba93793aaff82c",
                      "files": {name: {"path": path.relative_to(ROOT).as_posix(),
                                       "sha256": file_hash(path), "bytes": path.stat().st_size}
                                for name, path in paths.items()},
                      "formula_replayed": "clip(clip(G)+raw_correction)",
                      "resources": lease.check(force=True), "created_utc": utc_now()}
            write_json(complete, result)
            _ledger("stage_completed", stage="meta_replay", result_sha256=file_hash(complete),
                    health=lease.health_snapshot())
            return result
        finally:
            reader.close()


def _family_record(name: str, fold_coefficients: list, final_coefficients: dict,
                   fold_stats: list[list[GridStats]], fold_indices: list[list[int]],
                   full_scores: list[float]) -> dict:
    cross = [_score_selected(fold_stats[target], fold_indices[target]) for target in (0, 1)]
    return {"family": name, "crossfit": {"wp_t0": cross[0], "wp_t1": cross[1],
                                          "wp": float(np.mean(cross))},
            "fold_coefficients": fold_coefficients, "final_coefficients": final_coefficients,
            "meta_full": {"wp_t0": full_scores[0], "wp_t1": full_scores[1],
                          "wp": float(np.mean(full_scores))},
            "exploratory": True,
            "limitation": "outer coefficient folds reuse OOF learners with overlapping residual train sets"}


def _transfer_replay() -> dict:
    """Hardlink the completed r9 replay into r10 without repeating computation."""
    destination = OUTPUT / "meta_replay"
    complete = destination / "complete.json"
    if complete.is_file():
        return _json(complete)
    parent = _json(REPLAY_PARENT / "complete.json")
    if (parent.get("schema") != "residual_raw_replay_v1" or parent.get("status") != "complete"
            or set(parent.get("files", {})) != {"G", "raw_A10C", "raw_A10L"}):
        raise ValueError("completed replay parent required")
    destination.mkdir(exist_ok=True)
    files = {}
    for name in ("G", "raw_A10C", "raw_A10L"):
        source = REPLAY_PARENT / f"{name}.npy"
        target = destination / f"{name}.npy"
        binding = parent["files"][name]
        if (source.stat().st_size != binding["bytes"] or file_hash(source) != binding["sha256"]):
            raise ValueError(f"replay parent changed: {name}")
        if not target.exists():
            os.link(source, target)
        if target.stat().st_size != binding["bytes"] or file_hash(target) != binding["sha256"]:
            raise ValueError(f"replay transfer changed: {name}")
        files[name] = {"path": target.relative_to(ROOT).as_posix(),
                       "sha256": binding["sha256"], "bytes": binding["bytes"]}
    result = {**parent, "files": files,
              "transferred_from": REPLAY_PARENT.relative_to(ROOT).as_posix(),
              "parent_complete_sha256": file_hash(REPLAY_PARENT / "complete.json"),
              "transfer_mode": "same-volume hardlink; identical bytes; no replay",
              "created_utc": utc_now()}
    write_json(complete, result, exclusive=True)
    _ledger("meta_replay_transferred", parent_complete_sha256=result["parent_complete_sha256"])
    return result


def _transfer_pass1_checkpoints(destination: Path) -> None:
    """Copy the four completed pre-bug pass1 checkpoints without aliases."""
    for fold in range(4):
        source = SELECTION_PARENT / f"pass1_fold{fold}.npz"
        target = destination / source.name
        if not target.exists():
            shutil.copy2(source, target)
        if file_hash(target) != file_hash(source):
            raise ValueError(f"pass1 checkpoint transfer changed: {fold}")


def _meta_formula_digest(family: dict, arrays: dict[str, np.ndarray]) -> str:
    """Hash exact final-formula predictions on ordered Meta without targets."""
    digest = hashlib.sha256()
    coefficients = family["final_coefficients"]
    for row in range(len(arrays["G"])):
        raw_sources = [np.asarray(arrays[name][row]) for name in SOURCE_NAMES]
        prediction = _leader_prediction(family["family"], coefficients,
                                        np.asarray(arrays["G"][row]),
                                        np.asarray(arrays["raw_A10C"][row]),
                                        np.asarray(arrays["raw_A10L"][row]), raw_sources)
        digest.update(memoryview(np.ascontiguousarray(prediction)).cast("B"))
    return digest.hexdigest()


def run_meta_selection() -> dict:
    """Cross-fit the frozen grids, select final Meta coefficients, freeze leaders."""
    inspected = _verify_ready()
    replay = _transfer_replay()
    required_replay = {"G", "raw_A10C", "raw_A10L"}
    if (replay.get("schema") != "residual_raw_replay_v1"
            or replay.get("status") != "complete"
            or replay.get("membership_sha256") != canonical_hash(inspected["meta"])
            or replay.get("folds_sha256") != "30def6815be923654a24c4ce70a13eec61a8c68c29e7b39f31ba93793aaff82c"
            or replay.get("formula_replayed") != "clip(clip(G)+raw_correction)"
            or set(replay.get("files", {})) != required_replay):
        raise PermissionError("exact bound raw replay required")
    replay_shape = (len(inspected["meta"]), SEQUENCE_LENGTH, 2)
    for name, binding in replay["files"].items():
        path = ROOT / binding["path"]
        if (not path.is_file() or path.stat().st_size != binding["bytes"]
                or file_hash(path) != binding["sha256"]):
            raise ValueError(f"raw replay artifact changed: {name}")
        probe = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            if probe.shape != replay_shape or probe.dtype != np.float32:
                raise ValueError(f"raw replay shape/dtype changed: {name}")
        finally:
            if getattr(probe, "_mmap", None) is not None:
                probe._mmap.close()
    output = OUTPUT / "meta_selection"
    complete = output / "complete.json"
    if complete.is_file():
        return _json(complete)
    from . import research_catboost_residual as cat
    from .research_scale_compare import ExactReader
    cat_inspected = cat.inspect_protocol()
    output.mkdir(exist_ok=True)
    with _pool().acquire("residual_ensemble", "meta_selection") as lease:
        _ledger("stage_started", stage="meta_selection", health=lease.health_snapshot())
        reader = ExactReader(cat._reader_protocol(cat_inspected, include_confirm=False), inspected["meta"])
        arrays = {
            "G": np.load(OUTPUT / "meta_replay/G.npy", mmap_mode="r", allow_pickle=False),
            "raw_A10C": np.load(OUTPUT / "meta_replay/raw_A10C.npy", mmap_mode="r", allow_pickle=False),
            "raw_A10L": np.load(OUTPUT / "meta_replay/raw_A10L.npy", mmap_mode="r", allow_pickle=False),
            "A10C": np.load(A10C_RUN / "oof/A10C.npy", mmap_mode="r", allow_pickle=False),
            "A10L": np.load(A10L_RUN / "oof/A10L.npy", mmap_mode="r", allow_pickle=False),
            "LIN": np.load(SCALE_RUN / "oof/LIN.npy", mmap_mode="r", allow_pickle=False),
        }
        alpha_stats = {model: [[None for _ in range(4)] for _ in range(2)]
                       for model in ("A10C", "A10L")}
        raw_stats = [[None for _ in range(4)] for _ in range(2)]
        row_by_seq = {seq: row for row, seq in enumerate(inspected["meta"])}
        checkpoint_root = output / "checkpoints"; checkpoint_root.mkdir(exist_ok=True)
        _transfer_pass1_checkpoints(checkpoint_root)
        try:
            pass1_candidates = {"c0": len(ALPHAS), "c1": len(ALPHAS),
                                "l0": len(ALPHAS), "l1": len(ALPHAS),
                                "r0": len(SIMPLEX), "r1": len(SIMPLEX)}
            for fold, held in enumerate(inspected["folds"]):
                binding = {"pass": 1, "fold": fold, "membership_sha256": canonical_hash(held),
                           "replay_sha256": file_hash(REPLAY_PARENT / "complete.json")}
                checkpoint = checkpoint_root / f"pass1_fold{fold}.npz"
                if checkpoint.is_file():
                    local = _load_grid_checkpoint(checkpoint, binding, pass1_candidates)
                    _ledger("meta_selection_pass1_fold_reused", fold=fold)
                else:
                    local = {key: GridStats(count) for key, count in pass1_candidates.items()}
                    for offset, seq in enumerate(held):
                        with lease.unit():
                            row = row_by_seq[seq]
                            _, target, mask = reader(seq)
                            for k in (0, 1):
                                local[f"c{k}"].update(target[:, k], _grid_for_alpha(
                                    arrays["G"][row], arrays["raw_A10C"][row], k), mask)
                                local[f"l{k}"].update(target[:, k], _grid_for_alpha(
                                    arrays["G"][row], arrays["raw_A10L"][row], k), mask)
                                sources = np.column_stack([arrays[name][row, :, k]
                                                           for name in SOURCE_NAMES])
                                local[f"r{k}"].update(target[:, k], _grid_for_simplex(sources), mask)
                        if (offset + 1) % 64 == 0:
                            _ledger("meta_selection_pass1_progress", fold=fold,
                                    sequences=offset + 1, health=lease.health_snapshot())
                    _save_grid_checkpoint(checkpoint, binding, local)
                for k in (0, 1):
                    alpha_stats["A10C"][k][fold] = local[f"c{k}"]
                    alpha_stats["A10L"][k][fold] = local[f"l{k}"]
                    raw_stats[k][fold] = local[f"r{k}"]

            selected_alpha, alpha_families = {}, {}
            for model, family in (("A10C", "CAL-C"), ("A10L", "CAL-L")):
                fold_coefficients, fold_indices = [], [[], []]
                for held in range(4):
                    one = []
                    for k in (0, 1):
                        train = _merge([alpha_stats[model][k][fold] for fold in range(4) if fold != held])
                        index, _ = _select_grid(train, ALPHAS)
                        fold_indices[k].append(index); one.append(float(ALPHAS[index]))
                    fold_coefficients.append({"held_fold": held, "alpha": one})
                final, full_scores = [], []
                for k in (0, 1):
                    full = _merge(alpha_stats[model][k])
                    index, score = _select_grid(full, ALPHAS)
                    final.append(float(ALPHAS[index])); full_scores.append(score)
                selected_alpha[model] = {"fold": [entry["alpha"] for entry in fold_coefficients],
                                         "final": final}
                alpha_families[family] = _family_record(
                    family, fold_coefficients, {"alpha": final}, alpha_stats[model],
                    fold_indices, full_scores)

            raw_fold_coefficients, raw_fold_indices = [], [[], []]
            for held in range(4):
                one = []
                for k in (0, 1):
                    train = _merge([raw_stats[k][fold] for fold in range(4) if fold != held])
                    index, _ = _select_grid(train, np.asarray(SIMPLEX))
                    raw_fold_indices[k].append(index); one.append([float(x) for x in SIMPLEX[index]])
                raw_fold_coefficients.append({"held_fold": held, "weights": one})
            raw_final, raw_full_scores = [], []
            for k in (0, 1):
                full = _merge(raw_stats[k])
                index, score = _select_grid(full, np.asarray(SIMPLEX))
                raw_final.append([float(x) for x in SIMPLEX[index]]); raw_full_scores.append(score)
            raw_family = _family_record("BLEND-RAW", raw_fold_coefficients,
                                        {"weights": raw_final}, raw_stats,
                                        raw_fold_indices, raw_full_scores)

            contexts = [selected_alpha["A10C"]["fold"][fold]
                        + selected_alpha["A10L"]["fold"][fold] for fold in range(4)]
            contexts.append(selected_alpha["A10C"]["final"] + selected_alpha["A10L"]["final"])
            calibrated_stats = [[[None for _ in range(4)] for _ in range(2)]
                                for _ in contexts]
            pass2_candidates = {"t0": len(SIMPLEX), "t1": len(SIMPLEX)}
            context_sha = _digest(contexts)
            for context, coefficients in enumerate(contexts):
                for fold, held in enumerate(inspected["folds"]):
                    binding = {"pass": 2, "context": context, "fold": fold,
                               "context_sha256": context_sha,
                               "membership_sha256": canonical_hash(held),
                               "replay_sha256": file_hash(OUTPUT / "meta_replay/complete.json")}
                    checkpoint = checkpoint_root / f"pass2_context{context}_fold{fold}.npz"
                    if checkpoint.is_file():
                        local = _load_grid_checkpoint(checkpoint, binding, pass2_candidates)
                        _ledger("meta_selection_pass2_fold_reused", context=context, fold=fold)
                    else:
                        local = {key: GridStats(count) for key, count in pass2_candidates.items()}
                        for offset, seq in enumerate(held):
                            with lease.unit():
                                row = row_by_seq[seq]
                                _, target, mask = reader(seq)
                                pred_c = alpha_prediction(arrays["G"][row], arrays["raw_A10C"][row],
                                                          coefficients[:2])
                                pred_l = alpha_prediction(arrays["G"][row], arrays["raw_A10L"][row],
                                                          coefficients[2:])
                                for k in (0, 1):
                                    sources = np.column_stack([pred_c[:, k], pred_l[:, k],
                                                               arrays["LIN"][row, :, k]])
                                    local[f"t{k}"].update(target[:, k],
                                                           _grid_for_simplex(sources), mask)
                            if (offset + 1) % 128 == 0:
                                _ledger("meta_selection_pass2_progress", context=context,
                                        fold=fold, sequences=offset + 1,
                                        health=lease.health_snapshot())
                        _save_grid_checkpoint(checkpoint, binding, local)
                    for k in (0, 1):
                        calibrated_stats[context][k][fold] = local[f"t{k}"]

            cal_fold_coefficients, cal_fold_indices = [], [[], []]
            for held in range(4):
                one = []
                for k in (0, 1):
                    train = _merge([calibrated_stats[held][k][fold]
                                    for fold in range(4) if fold != held])
                    index, _ = _select_grid(train, np.asarray(SIMPLEX))
                    cal_fold_indices[k].append(index); one.append([float(x) for x in SIMPLEX[index]])
                cal_fold_coefficients.append({"held_fold": held,
                                              "alpha_A10C": selected_alpha["A10C"]["fold"][held],
                                              "alpha_A10L": selected_alpha["A10L"]["fold"][held],
                                              "weights": one})
            cal_final, cal_full_scores = [], []
            for k in (0, 1):
                full = _merge(calibrated_stats[4][k])
                index, score = _select_grid(full, np.asarray(SIMPLEX))
                cal_final.append([float(x) for x in SIMPLEX[index]]); cal_full_scores.append(score)
            # Context-specific alphas mean each held fold has a different grid.
            cal_cross = []
            for k in (0, 1):
                selected = []
                for held in range(4):
                    index = cal_fold_indices[k][held]
                    selected.append(_take(calibrated_stats[held][k][held], index))
                cal_cross.append(float(_merge(selected).scores()[0]))
            cal_family = {
                "family": "BLEND-CAL",
                "crossfit": {"wp_t0": cal_cross[0], "wp_t1": cal_cross[1],
                             "wp": float(np.mean(cal_cross))},
                "fold_coefficients": cal_fold_coefficients,
                "final_coefficients": {"alpha_A10C": selected_alpha["A10C"]["final"],
                                       "alpha_A10L": selected_alpha["A10L"]["final"],
                                       "weights": cal_final},
                "meta_full": {"wp_t0": cal_full_scores[0], "wp_t1": cal_full_scores[1],
                              "wp": float(np.mean(cal_full_scores))},
                "exploratory": True,
                "limitation": "outer coefficient folds reuse OOF learners with overlapping residual train sets",
            }

            families = {**alpha_families, "BLEND-RAW": raw_family, "BLEND-CAL": cal_family}
            standalone = max((families["CAL-C"], families["CAL-L"]),
                             key=lambda item: (item["crossfit"]["wp"], item["family"] == "CAL-C"))
            ensemble = max((families["BLEND-RAW"], families["BLEND-CAL"]),
                           key=lambda item: (item["crossfit"]["wp"], item["family"] == "BLEND-RAW"))
            formula_digests = {item["family"]: _meta_formula_digest(item, arrays)
                               for item in (standalone, ensemble)}
            if formula_digests[standalone["family"]] == formula_digests[ensemble["family"]]:
                alternative = families["BLEND-CAL" if ensemble["family"] == "BLEND-RAW" else "BLEND-RAW"]
                formula_digests[alternative["family"]] = _meta_formula_digest(alternative, arrays)
                ensemble = (alternative if formula_digests[standalone["family"]]
                             != formula_digests[alternative["family"]] else None)
            leaders = [standalone] + ([] if ensemble is None else [ensemble])
            selection = {"schema": "residual_ensemble_meta_selection_v1", "status": "complete",
                         "recipe_sha256": _digest(recipe_contract()), "families": families,
                         "leader_rule": recipe_contract()["selection"],
                         "leaders": [item["family"] for item in leaders],
                         "meta_prediction_sha256": {item["family"]: formula_digests[item["family"]]
                                                    for item in leaders},
                         "u512_opened": False, "created_utc": utc_now()}
            write_json(output / "selection.json", selection)
            leader_record = {"schema": "residual_ensemble_leaders_v1", "status": "frozen",
                             "selection_sha256": file_hash(output / "selection.json"),
                             "leaders": [{"family": item["family"],
                                          "coefficients": item["final_coefficients"],
                                          "crossfit": item["crossfit"], "meta_full": item["meta_full"],
                                          "meta_predictions_sha256": formula_digests[item["family"]]}
                                         for item in leaders],
                             "frozen_before_u512": True, "created_utc": utc_now()}
            write_json(output / "leaders.json", leader_record)
            result = {"status": "complete", "selection_sha256": file_hash(output / "selection.json"),
                      "leaders_sha256": file_hash(output / "leaders.json"),
                      "leaders": leader_record["leaders"], "resources": lease.check(force=True),
                      "created_utc": utc_now()}
            write_json(complete, result)
            _ledger("stage_completed", stage="meta_selection", result_sha256=file_hash(complete),
                    leaders_sha256=result["leaders_sha256"], health=lease.health_snapshot())
            return result
        finally:
            reader.close()
            for array in arrays.values():
                if getattr(array, "_mmap", None) is not None:
                    array._mmap.close()


def register_planned_rows() -> dict:
    """Register the two frozen slots under the existing shared document lock."""
    _verify_ready()
    from .research_parallel import _file_lock
    path = ROOT / "docs/model_results.md"
    lock = ROOT / "artifacts/coordination/parallel_workers_v1/model_results.lock"
    rows = [
        "| A14-CAL: лучший residual-alpha | U512 · план | — | — | — | — |  | Коэффициенты выбираются только на Meta OOF; лидер ещё не заморожен |",
        "| A14-ENS: лучший A10C/A10L/LIN ensemble | U512 · план | — | — | — | — |  | Коэффициенты выбираются только на Meta OOF; лидер ещё не заморожен |",
    ]
    with _file_lock(lock, 10):
        text = path.read_text(encoding="utf-8")
        if all(row.split(" |", 1)[0] in text for row in rows):
            return {"status": "already_registered"}
        marker = "| MIX: лучший residual отдельно для t0/t1 |"
        position = text.find(marker)
        if position < 0:
            raise ValueError("canonical MIX planned row not found")
        line_end = text.find("\n", position) + 1
        addition = "\n".join(row for row in rows if row.split(" |", 1)[0] not in text) + "\n"
        updated = text[:line_end] + addition + text[line_end:]
        temporary = path.with_name(path.name + ".a14.tmp")
        temporary.write_text(updated, encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    receipt = {"schema": "residual_ensemble_plan_registration_v1", "status": "complete",
               "document_sha256": file_hash(path), "rows": ["A14-CAL", "A14-ENS"],
               "created_utc": utc_now()}
    write_json(OUTPUT / "plan_registration.json", receipt, exclusive=True)
    _ledger("planned_rows_registered", document_sha256=receipt["document_sha256"])
    return receipt


def _leader_prediction(family: str, coefficients: dict, base: np.ndarray,
                       corr_c: np.ndarray, corr_l: np.ndarray,
                       raw_sources: list[np.ndarray]) -> np.ndarray:
    if family == "CAL-C":
        return alpha_prediction(base, corr_c, coefficients["alpha"])
    if family == "CAL-L":
        return alpha_prediction(base, corr_l, coefficients["alpha"])
    if family == "BLEND-RAW":
        return convex_prediction(raw_sources, coefficients["weights"])
    if family == "BLEND-CAL":
        calibrated_c = alpha_prediction(base, corr_c, coefficients["alpha_A10C"])
        calibrated_l = alpha_prediction(base, corr_l, coefficients["alpha_A10L"])
        return convex_prediction([calibrated_c, calibrated_l, raw_sources[2]], coefficients["weights"])
    raise ValueError(f"unknown frozen family: {family}")


def run_u512() -> dict:
    """Evaluate only immutable Meta-selected leaders on exact ordered U512."""
    inspected = _verify_ready()
    leaders_path = OUTPUT / "meta_selection/leaders.json"
    leaders = _json(leaders_path)
    if (leaders.get("status") != "frozen" or not leaders.get("frozen_before_u512")
            or leaders.get("selection_sha256") != file_hash(OUTPUT / "meta_selection/selection.json")):
        raise PermissionError("immutable leaders required before U512")
    _verify_deferred_u512(_json(OUTPUT / "protocol.json"))
    output = OUTPUT / "u512"
    complete = output / "complete.json"
    if complete.is_file():
        return _json(complete)
    import torch  # noqa: F401 -- preserve the proven Windows DLL import order
    import catboost as cb
    import lightgbm as lgb
    from . import research_catboost_residual as cat
    from . import research_lgb_residual as lgb_res
    from .research_scale import routed_specialist_predictions
    from .research_scale_compare import ExactReader, _load_scale_predictors
    from .research_residual import residual_features

    cat_inspected = cat.inspect_protocol()
    output.mkdir(exist_ok=True)
    with _pool().acquire("residual_ensemble", "u512") as lease:
        _ledger("stage_started", stage="u512", leaders_sha256=file_hash(leaders_path),
                health=lease.health_snapshot())
        reader = ExactReader(cat._reader_protocol(cat_inspected, include_confirm=True), inspected["meta"])
        saved_c = np.load(A10C_RUN / "benchmark/attempt_001/A10C/predictions.npy",
                          mmap_mode="r", allow_pickle=False)
        saved_l = np.load(A10L_RUN / "benchmark/attempt_001/A10L/predictions.npy",
                          mmap_mode="r", allow_pickle=False)
        saved_lin = np.load(U512_RUN / "five_plus_two_lin/predictions.npy",
                            mmap_mode="r", allow_pickle=False).reshape(512, SEQUENCE_LENGTH, 2)
        try:
            with np.load(SCALE_RUN / "scaler.npz", allow_pickle=False) as saved:
                scaler = (saved["mean"].copy(), saved["scale"].copy())
            pair_c = cat.load_pair(cb, _completed_attempt(A10C_RUN / "final/A10C"), "A10C")
            pair_l = lgb_res.load_pair(lgb, _completed_attempt(A10L_RUN / "final/A10L"), "A10L")
            shape = (len(inspected["u512"]), SEQUENCE_LENGTH, 2)
            mappings, moment_maps = {}, {}
            for leader in leaders["leaders"]:
                family = leader["family"]
                directory = output / family; directory.mkdir(exist_ok=True)
                prediction_path = directory / "predictions.npy"
                moments_path = directory / "sequence_moments.npy"
                prediction_mode = "r+" if prediction_path.is_file() else "w+"
                moment_mode = "r+" if moments_path.is_file() else "w+"
                mappings[family] = np.lib.format.open_memmap(
                    prediction_path, mode=prediction_mode, dtype=np.float32, shape=shape)
                moment_maps[family] = np.lib.format.open_memmap(
                    moments_path, mode=moment_mode, dtype=np.float64,
                    shape=(len(inspected["u512"]), len(MOMENT_NAMES), 2))
                if (mappings[family].shape != shape or mappings[family].dtype != np.float32
                        or moment_maps[family].shape != (512, len(MOMENT_NAMES), 2)
                        or moment_maps[family].dtype != np.float64):
                    raise ValueError("U512 resume array shape/dtype changed")
            rows_path = output / "scored_rows.npy"
            rows_map = np.lib.format.open_memmap(rows_path, mode="r+" if rows_path.is_file() else "w+",
                                                 dtype=np.int64, shape=(512,))
            progress_path = output / "progress.json"
            start = 0
            if progress_path.is_file():
                progress = _json(progress_path)
                start = int(progress.get("next_position", -1))
                if not 0 <= start <= 512:
                    raise ValueError("invalid U512 resume position")
                prefix = {family: {"predictions": _array_digest(mappings[family][:start]),
                                   "moments": _array_digest(moment_maps[family][:start])}
                          for family in mappings}
                if (progress.get("schema") != "residual_ensemble_u512_progress_v1"
                        or progress.get("membership_sha256") != canonical_hash(inspected["u512"])
                        or progress.get("leaders_sha256") != file_hash(leaders_path)
                        or progress.get("prefix_sha256") != prefix
                        or progress.get("rows_sha256") != _array_digest(rows_map[:start])):
                    raise ValueError("invalid U512 resume checkpoint")
                _ledger("u512_blocks_reused", sequences=start)
            with ExitStack() as stack:
                predictors = _load_scale_predictors(stack)
                for position in range(start, len(inspected["u512"])):
                    seq = inspected["u512"][position]
                    with lease.unit():
                        raw, target, mask = reader(seq)
                        scaled = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
                        global_prediction = np.asarray(predictors["G"](scaled), dtype=np.float32)
                        route, specialist = routed_specialist_predictions(
                            raw, scaled, cat_inspected["candidate"]["gate"],
                            [predictors[name] for name in ("E1", "E2", "E3", "E4")])
                        values = residual_features(scaled, route, global_prediction, specialist)
                        base = np.ascontiguousarray(np.clip(values[:, 116:118], -2, 2), dtype=np.float32)
                        corr_c = pair_c.predict(values, num_threads=4)
                        corr_l = pair_l.predict(values, num_threads=4)
                        if not np.array_equal(alpha_prediction(base, corr_c, [1, 1]), saved_c[position]):
                            raise ValueError("A10C final replay differs on U512")
                        if not np.array_equal(alpha_prediction(base, corr_l, [1, 1]), saved_l[position]):
                            raise ValueError("A10L final replay differs on U512")
                        sources = [np.asarray(saved_c[position]), np.asarray(saved_l[position]),
                                   np.asarray(saved_lin[position])]
                        for leader in leaders["leaders"]:
                            family = leader["family"]
                            prediction = _leader_prediction(family, leader["coefficients"], base,
                                                            corr_c, corr_l, sources)
                            mappings[family][position] = prediction
                            one = GlobalWeightedPearson(); one.update(target, prediction, mask)
                            moment_maps[family][position] = _moments(one)
                        rows_map[position] = int(mask.sum())
                    if (position + 1) % 16 == 0 or position + 1 == len(inspected["u512"]):
                        for mapping in [*mappings.values(), *moment_maps.values(), rows_map]:
                            mapping.flush()
                        next_position = position + 1
                        progress = {
                            "schema": "residual_ensemble_u512_progress_v1",
                            "membership_sha256": canonical_hash(inspected["u512"]),
                            "leaders_sha256": file_hash(leaders_path),
                            "next_position": next_position,
                            "prefix_sha256": {
                                family: {"predictions": _array_digest(mappings[family][:next_position]),
                                         "moments": _array_digest(moment_maps[family][:next_position])}
                                for family in mappings},
                            "rows_sha256": _array_digest(rows_map[:next_position]),
                            "created_utc": utc_now(),
                        }
                        temporary = progress_path.with_suffix(".tmp")
                        write_json(temporary, progress)
                        os.replace(temporary, progress_path)
                        _ledger("u512_progress", sequences=next_position,
                                health=lease.health_snapshot())
            control_dir = A10C_RUN / "benchmark/attempt_001/control"
            control = _json(control_dir / "metrics.json")
            if abs(control["wp"] - 0.41323955166275517) > 1e-15:
                raise ValueError("U512 control changed")
            metrics, comparisons = {}, {}
            for leader in leaders["leaders"]:
                family = leader["family"]
                directory = output / family
                totals = _metric_from_sequence_moments(moment_maps[family], rows_map)
                np.savez(directory / "moments.npz", seq_ix=np.asarray(inspected["u512"], np.int64),
                         moments=np.asarray(moment_maps[family]), rows=np.asarray(rows_map),
                         names=np.asarray(MOMENT_NAMES))
                metric = {**totals.result(), "sequence_count": 512,
                          "membership_sha256": canonical_hash(inspected["u512"]),
                          "predictions_sha256": file_hash(directory / "predictions.npy"),
                          "moments_sha256": file_hash(directory / "moments.npz")}
                write_json(directory / "metrics.json", metric)
                metrics[family] = metric
                comparisons[family] = paired_comparison(directory, control_dir)
            result = {"schema": "residual_ensemble_u512_v1", "status": "complete",
                      "development_reused": True, "independent_holdout_claim": False,
                      "membership_sha256": canonical_hash(inspected["u512"]),
                      "leaders_sha256": file_hash(leaders_path), "metrics": metrics,
                      "control": control,
                      "delta_to_control": {family: {key: metric[key] - control[key]
                                                    for key in ("wp_t0", "wp_t1", "wp")}
                                           for family, metric in metrics.items()},
                      "paired": comparisons, "resources": lease.check(force=True),
                      "created_utc": utc_now()}
            write_json(output / "result.json", result)
            write_json(complete, {"status": "complete", "result_sha256": file_hash(output / "result.json"),
                                  "created_utc": utc_now()})
            _ledger("stage_completed", stage="u512", result_sha256=file_hash(output / "result.json"),
                    health=lease.health_snapshot())
            return result
        finally:
            reader.close()
            for mapping in [*list(locals().get("mappings", {}).values()),
                            *list(locals().get("moment_maps", {}).values()),
                            *([locals()["rows_map"]] if "rows_map" in locals() else [])]:
                mapping.flush()
                if getattr(mapping, "_mmap", None) is not None: mapping._mmap.close()
            for mapping in (saved_c, saved_l, saved_lin):
                if getattr(mapping, "_mmap", None) is not None: mapping._mmap.close()


def _format(value: float) -> str:
    return f"{value:.6f}".replace(".", ",")


def publish() -> dict:
    """Replace only A14 planned rows, sort the completed U512 block, seal evidence."""
    _verify_ready()
    result_path = SCIENCE_PARENT / "u512/result.json"
    leaders_path = SCIENCE_PARENT / "meta_selection/leaders.json"
    complete_path = SCIENCE_PARENT / "u512/complete.json"
    result = _json(result_path)
    leaders = _json(leaders_path)
    complete = _json(complete_path)
    if (result.get("schema") != "residual_ensemble_u512_v1" or result.get("status") != "complete"
            or result.get("membership_sha256") != "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
            or result.get("leaders_sha256") != file_hash(leaders_path)
            or abs(result.get("control", {}).get("wp", np.nan) - 0.41323955166275517) > 1e-15
            or complete.get("result_sha256") != file_hash(result_path)):
        raise ValueError("complete bound U512 result required for publication")
    expected_families = [item["family"] for item in leaders.get("leaders", [])]
    if (not 1 <= len(expected_families) <= 2
            or set(result.get("metrics", {})) != set(expected_families)
            or set(result.get("delta_to_control", {})) != set(expected_families)):
        raise ValueError("U512 metric family set differs from frozen leaders")
    for family in expected_families:
        metric = result["metrics"][family]
        if (metric.get("sequence_count") != 512 or metric.get("rows") != 10189312
                or metric.get("membership_sha256") != result["membership_sha256"]
                or any(not np.isfinite(metric.get(key, np.nan))
                       for key in ("wp_t0", "wp_t1", "wp"))):
            raise ValueError(f"invalid complete U512 metric: {family}")
    from .research_parallel import _file_lock
    path = ROOT / "docs/model_results.md"
    lock = ROOT / "artifacts/coordination/parallel_workers_v1/model_results.lock"
    family_to_slot = {leaders["leaders"][0]["family"]: "A14-CAL"}
    if len(leaders["leaders"]) > 1:
        family_to_slot[leaders["leaders"][1]["family"]] = "A14-ENS"
    replacements = {}
    for family, slot in family_to_slot.items():
        metric = result["metrics"][family]
        delta = result["delta_to_control"][family]["wp"]
        coefficients = next(item["coefficients"] for item in leaders["leaders"]
                            if item["family"] == family)
        link = f"../artifacts/runs/residual_ensemble_a14r11_20261104/u512/{family}/metrics.json"
        replacements[slot] = (
            f"| [{slot}: {family}]({link}) | U512 | {_format(metric['wp_t0'])} | "
            f"{_format(metric['wp_t1'])} | **{_format(metric['wp'])}** | **{delta:+.6f}** |  | "
            f"Сопоставимый development-результат; coefficients `{json.dumps(coefficients, separators=(',', ':'))}` |"
        )
    with _file_lock(lock, 10):
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        registered_slots = {"A14-CAL", "A14-ENS"}
        found = set()
        for index, line in enumerate(lines):
            for slot in registered_slots:
                if line.startswith(f"| {slot}:"):
                    found.add(slot)
        if found != registered_slots:
            raise ValueError("registered A14 rows missing under lock")
        # Remove own rows, then merge completed linked rows into the sorted U512 block.
        kept, seen = [], set()
        for line in lines:
            slot = next((slot for slot in registered_slots
                         if line.startswith(f"| {slot}:") or line.startswith(f"| [{slot}:")), None)
            if slot:
                if slot in seen: raise ValueError(f"duplicate {slot} row")
                seen.add(slot)
            else:
                kept.append(line)
        if seen != registered_slots:
            raise ValueError("registered A14 rows missing under lock")
        header = next((i for i, line in enumerate(kept) if line.startswith("| Модель / рецепт |")), None)
        if header is None:
            raise ValueError("U512 table header missing")
        start, end = header + 2, header + 2
        while end < len(kept) and kept[end].startswith("| ["):
            end += 1
        completed_rows = kept[start:end] + list(replacements.values())
        def mean_wp(line):
            fields = line.split("|")
            if len(fields) != 10:
                raise ValueError("unexpected U512 row shape")
            return float(fields[5].strip().strip("*").replace(",", "."))
        completed_rows.sort(key=mean_wp, reverse=True)
        kept[start:end] = completed_rows
        updated = "\n".join(kept) + "\n"
        temporary = path.with_name(path.name + ".a14.tmp")
        temporary.write_text(updated, encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    publication = {"schema": "residual_ensemble_publication_v1", "status": "complete",
                   "rows": replacements, "document_sha256": file_hash(path),
                   "result_sha256": file_hash(result_path),
                   "science_parent": SCIENCE_PARENT.relative_to(ROOT).as_posix(),
                   "created_utc": utc_now()}
    write_json(OUTPUT / "publication.json", publication, exclusive=True)
    _ledger("publication_completed", document_sha256=publication["document_sha256"],
            result_sha256=publication["result_sha256"],
            science_parent=publication["science_parent"])
    files = {item.relative_to(OUTPUT).as_posix(): {"sha256": file_hash(item), "bytes": item.stat().st_size}
             for item in OUTPUT.rglob("*") if item.is_file() and item.name != "manifest.json"}
    manifest = {"schema": "residual_ensemble_artifacts_v1", "status": "complete",
                "files": files, "files_sha256": _digest(files), "created_utc": utc_now()}
    write_json(OUTPUT / "manifest.json", manifest, exclusive=True)
    completion = {"schema": "residual_ensemble_completion_v1", "status": "complete",
                  "manifest_sha256": file_hash(OUTPUT / "manifest.json"),
                  "publication_sha256": file_hash(OUTPUT / "publication.json"),
                  "created_utc": utc_now()}
    write_json(OUTPUT / "completion.json", completion, exclusive=True)
    return completion


if __name__ == "__main__":
    print(json.dumps(prepare(), ensure_ascii=False, indent=2, allow_nan=False))
