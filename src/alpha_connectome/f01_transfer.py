"""Fail-closed contracts for the F01 A16 transfer experiment.

This module prepares and validates the frozen experiment.  It deliberately
does not expose a training or U512 entry point: those stages require a later
authorization bound to the final implementation freeze.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping

import numpy as np

from .features import FEATURE_NAMES
from .research import canonical_hash, file_hash


ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "configs/experiment_f01_a16_transfer_v1.recipe.freeze.json"
SPLIT_FREEZE = ROOT / "configs/experiment_f01_a16_alldata_v1.split.freeze.json"
READER_FREEZE = ROOT / "configs/experiment_f01_a16_alldata_v1.reader.freeze.json"
U512_MEMBERSHIP_SHA256 = "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
SOURCE_NAMES = ("A10C", "A10L", "LIN")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate_payload(document: Mapping, *, name: str) -> None:
    payload = document.get("payload_sha256")
    body = {key: value for key, value in document.items() if key != "payload_sha256"}
    if not isinstance(payload, str) or canonical_hash(body) != payload:
        raise ValueError(f"{name} canonical payload changed")


def _bindings(value):
    if isinstance(value, Mapping):
        if {"path", "sha256", "bytes"} <= set(value):
            yield value
        for child in value.values():
            yield from _bindings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _bindings(child)


def verify_bound_files(recipe: Mapping, *, root: Path = ROOT) -> int:
    """Verify every unique path/size/SHA binding embedded in the recipe."""
    seen: dict[str, tuple[str, int]] = {}
    for binding in _bindings(recipe):
        relative = binding["path"]
        expected = (binding["sha256"], binding["bytes"])
        if relative in seen and seen[relative] != expected:
            raise ValueError(f"conflicting bindings for {relative}")
        seen[relative] = expected
    for relative, (digest, size) in seen.items():
        path = root / relative
        if not path.is_file() or path.stat().st_size != size or file_hash(path) != digest:
            raise ValueError(f"frozen file changed: {relative}")
    return len(seen)


def inspect_recipe(*, verify_files: bool = True) -> dict:
    """Validate the closed recipe without opening data or allocating CUDA."""
    recipe, split, reader = _json(RECIPE), _json(SPLIT_FREEZE), _json(READER_FREEZE)
    validate_payload(recipe, name="F01 recipe")
    validate_payload(split, name="F01 split")
    validate_payload(reader, name="F01 reader")
    if any(recipe.get(name) is not False for name in (
        "run_permission", "data_access_permission", "meta_generation_permission",
        "meta_selection_permission", "u512_permission", "submission_permission",
    )):
        raise PermissionError("pre-run F01 recipe must keep every execution permission closed")
    if recipe["split"]["split_payload_sha256"] != split["payload_sha256"]:
        raise ValueError("recipe/split payload binding changed")
    if recipe["split"]["reader_payload_sha256"] != reader["payload_sha256"]:
        raise ValueError("recipe/reader payload binding changed")

    members = split["memberships"]
    comparison = recipe["exact_u512_comparison_binding"]
    u512_manifest = _json(ROOT / comparison["manifest"]["path"])
    validate_payload(u512_manifest, name="exact U512 manifest")
    base, meta = (tuple(map(int, members[name])) for name in ("base", "meta"))
    u512 = tuple(map(int, u512_manifest["ordered_seq_ix"]))
    if (len(base), len(meta), len(u512)) != (9920, 2048, 512):
        raise ValueError("F01 partition counts changed")
    if len(set(base) | set(meta) | set(u512)) != 12480:
        raise ValueError("F01 partition is not an exact disjoint census")
    if set(base) & set(meta) or set(base) & set(u512) or set(meta) & set(u512):
        raise ValueError("F01 partition overlap")
    if comparison["membership_sha256"] != U512_MEMBERSHIP_SHA256:
        raise ValueError("exact U512 membership binding changed")
    if u512_manifest["membership_sha256"] != U512_MEMBERSHIP_SHA256:
        raise ValueError("exact U512 manifest membership changed")
    source_map = reader["source_by_seq"]
    if set(map(int, source_map)) != set(base) | set(meta):
        raise ValueError("reader source map differs from Base/Meta")

    router = FoldTransferRouter(recipe)
    for fold in range(4):
        router.oof_models(fold)
    checked = verify_bound_files(recipe) if verify_files else 0
    return {
        "status": "PASS",
        "base_sequences": len(base),
        "meta_sequences": len(meta),
        "u512_sequences": len(u512),
        "u512_membership_sha256": comparison["membership_sha256"],
        "verified_file_bindings": checked,
        "execution_permissions": "closed",
    }


@dataclass(frozen=True)
class ScaledRaw:
    ge: np.ndarray
    residual: np.ndarray


class DualScalerContract:
    """Keep new G/E scaling separate from the frozen residual raw112 block."""

    def __init__(self, ge_mean, ge_scale, residual_mean, residual_scale):
        width = len(FEATURE_NAMES)
        arrays = tuple(np.asarray(value, dtype=np.float32) for value in (
            ge_mean, ge_scale, residual_mean, residual_scale,
        ))
        if any(value.shape != (width,) or not np.isfinite(value).all() for value in arrays):
            raise ValueError("dual scaler requires four finite raw112 vectors")
        if np.any(arrays[1] <= 0) or np.any(arrays[3] <= 0):
            raise ValueError("dual scaler scales must be positive")
        self.ge_mean, self.ge_scale, self.residual_mean, self.residual_scale = arrays

    @classmethod
    def from_npz(cls, ge_path: Path | str, residual_path: Path | str):
        with np.load(ge_path, allow_pickle=False) as ge, np.load(residual_path, allow_pickle=False) as old:
            return cls(ge["mean"], ge["scale"], old["mean"], old["scale"])

    def transform(self, raw: np.ndarray) -> ScaledRaw:
        raw = np.asarray(raw)
        if (raw.dtype != np.float32 or raw.ndim != 2 or raw.shape[1] != len(FEATURE_NAMES)
                or not np.isfinite(raw).all()):
            raise ValueError("raw input must be finite float32 [steps,112]")
        return ScaledRaw(
            np.ascontiguousarray((raw - self.ge_mean) / self.ge_scale, dtype=np.float32),
            np.ascontiguousarray((raw - self.residual_mean) / self.residual_scale, dtype=np.float32),
        )

    def compose_residual(self, raw: np.ndarray, route: int, global_prediction,
                         specialist_prediction) -> np.ndarray:
        from .research_residual import residual_features
        scaled = self.transform(raw)
        return residual_features(
            scaled.residual, route, np.asarray(global_prediction), np.asarray(specialist_prediction)
        )


class FoldTransferRouter:
    """Select only residual artifacts trained without the held Meta fold."""

    def __init__(self, recipe: Mapping):
        self.models = recipe["frozen_transfer_models"]
        for name in SOURCE_NAMES:
            folds = self.models[name].get("oof_fold_models", {})
            if set(folds) != {"0", "1", "2", "3"}:
                raise ValueError(f"{name} does not bind exactly four OOF folds")

    def oof_models(self, held_fold: int) -> dict:
        if type(held_fold) is not int or held_fold not in range(4):
            raise ValueError("held fold must be 0..3")
        key = str(held_fold)
        selected = {name: self.models[name]["oof_fold_models"][key] for name in SOURCE_NAMES}
        final_paths = {
            binding["path"] for name in SOURCE_NAMES
            for binding in _bindings(self.models[name].get("final", {}))
        }
        selected_paths = {binding["path"] for value in selected.values() for binding in _bindings(value)}
        if selected_paths & final_paths:
            raise ValueError("final residual artifact leaked into OOF routing")
        return selected

    def cuda_tree_pair(self, family: str, held_fold: int, *, device: str = "cuda"):
        if family not in ("A10C", "A10L"):
            raise ValueError("CUDA tree family must be A10C or A10L")
        from .research_gpu_trees import (
            CudaCatBoostRegressor, CudaLightGBMRegressor, CudaRegressorPair,
        )
        bindings = self.oof_models(held_fold)[family]["models"]
        constructor = CudaCatBoostRegressor if family == "A10C" else CudaLightGBMRegressor
        paths = [ROOT / bindings[f"t{target}"]["path"] for target in (0, 1)]
        return CudaRegressorPair(*(constructor.from_file(path, device=device) for path in paths))

    def cuda_linear(self, held_fold: int, *, device: str = "cuda"):
        from .research_t01_gpu import CudaLinearResidual
        binding = self.oof_models(held_fold)["LIN"]["model"]
        return CudaLinearResidual(ROOT / binding["path"], device=device)


def a14_simplex() -> tuple[tuple[np.float32, np.float32, np.float32], ...]:
    return tuple(
        (np.float32(i / 10), np.float32(j / 10), np.float32((10 - i - j) / 10))
        for i in range(11) for j in range(11 - i)
    )


def a16_grid() -> np.ndarray:
    return np.asarray([i / 100 for i in range(101)], dtype=np.float32)


def blend_a14(sources: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Target-wise float32 blend of [A10C,A10L,LIN]."""
    sources, weights = np.asarray(sources), np.asarray(weights)
    if (sources.dtype != np.float32 or sources.ndim != 3 or sources.shape[1:] != (3, 2)
            or weights.dtype != np.float32 or weights.shape != (2, 3)):
        raise ValueError("A14 expects float32 sources [rows,3,2] and weights [2,3]")
    result = np.empty((len(sources), 2), dtype=np.float32)
    for target in (0, 1):
        result[:, target] = sources[:, :, target] @ weights[target]
    return result


def blend_a16(a14: np.ndarray, a11l: np.ndarray, a11l_weight: np.ndarray) -> np.ndarray:
    """Target-wise float32 A14/A11L blend; weight is the A11L share."""
    a14, a11l, weight = np.asarray(a14), np.asarray(a11l), np.asarray(a11l_weight)
    if (a14.dtype != np.float32 or a14.ndim != 2 or a14.shape[1] != 2
            or a11l.dtype != np.float32 or a11l.shape != a14.shape
            or weight.dtype != np.float32 or weight.shape != (2,)):
        raise ValueError("A16 expects aligned float32 [rows,2] and weight [2]")
    return (a14 * (np.float32(1) - weight) + a11l * weight).astype(np.float32, copy=False)


def require_cuda_selection(device: str = "cuda"):
    import torch
    selected = torch.device(device)
    if selected.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("F01 learned selection requires CUDA; CPU fallback is forbidden")
    return selected
