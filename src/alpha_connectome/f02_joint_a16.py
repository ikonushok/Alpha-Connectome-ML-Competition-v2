"""Joint final-objective selector over the four frozen A16 sources.

F02 consumes only the published F01 Meta evidence.  It never trains or replays
G/E or residual models and has no U512 entry point.  Learned blend selection is
GPU-only and executes inside an explicitly authorized atomic transaction.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Mapping, Sequence

import numpy as np
import torch

from .f01_transfer import a14_simplex, a16_grid
from .metric import GlobalWeightedPearson
from .research import canonical_hash, file_hash, utc_now, write_json


ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "configs/experiment_f02_joint_a16_v1.recipe.freeze.json"
PREFLIGHT = ROOT / "configs/experiment_f02_joint_a16_v1.preflight.json"
F01_EVIDENCE = ROOT / "artifacts/runs/f01_a16_transfer_20261109"
EVIDENCE = ROOT / "artifacts/runs/f02_joint_a16_20261110"
SOURCE_NAMES = ("A10C", "A10L", "LIN", "A11L")
TARGETS = 2
STEPS = 20_000


def _json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _local(relative: str | Path) -> Path:
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("binding leaves the repository")
    return path


def _payload_valid(document: Mapping) -> bool:
    return document.get("payload_sha256") == canonical_hash(
        {key: value for key, value in document.items() if key != "payload_sha256"}
    )


def joint_grid() -> np.ndarray:
    """Return the unique historical A14/A11L search space as four weights.

    Rows 0..6599 enumerate A11L shares 0.00..0.99, then the 66 historical
    A14 simplex points.  The final row is the unique A11L-only point.
    """
    simplex = np.asarray(a14_simplex(), dtype=np.float32)
    rows = []
    for share in a16_grid()[:-1]:
        left = (np.float32(1) - share) * simplex
        rows.append(np.column_stack((left, np.full(len(left), share, np.float32))))
    rows.append(np.asarray([[0, 0, 0, 1]], dtype=np.float32))
    return np.ascontiguousarray(np.concatenate(rows), dtype=np.float32)


def nested_to_joint(a14_weights: Sequence[float], a11l_share: float) -> np.ndarray:
    a14 = np.asarray(a14_weights, dtype=np.float32)
    share = np.float32(a11l_share)
    if a14.shape != (3,) or np.any(a14 < 0) or not np.isclose(a14.sum(), 1):
        raise ValueError("A14 anchor must be one three-source simplex row")
    if not np.float32(0) <= share <= np.float32(1):
        raise ValueError("A11L share must be in [0,1]")
    return np.concatenate(((np.float32(1) - share) * a14, [share])).astype(np.float32)


def _binding_errors(bindings: Mapping, *, verify_files: bool) -> list[str]:
    errors = []
    for name, binding in bindings.items():
        path = _local(binding["path"])
        if not path.is_file():
            errors.append(f"missing binding {name}")
            continue
        if verify_files and (
            path.stat().st_size != binding["bytes"] or file_hash(path) != binding["sha256"]
        ):
            errors.append(f"changed binding {name}")
    return errors


def inspect_recipe(*, verify_files: bool = True) -> dict:
    """Fail-closed static inspection; never allocates CUDA or reads U512."""
    recipe = _json(RECIPE)
    if not _payload_valid(recipe):
        raise ValueError("F02 recipe payload changed")
    if recipe.get("status") != "FROZEN_AWAITING_SEPARATE_RUN_PERMISSION":
        raise ValueError("F02 recipe is not closed")
    errors = _binding_errors(recipe["bindings"], verify_files=verify_files)
    if errors:
        raise ValueError("; ".join(errors))

    if verify_files:
        from .research_scale_io import verify_artifacts
        manifest = verify_artifacts(F01_EVIDENCE)
        if file_hash(F01_EVIDENCE / "artifact_manifest.json") != recipe["f01_evidence"]["manifest_sha256"]:
            raise ValueError("F01 evidence manifest binding changed")
        if manifest.get("status") != "completed":
            raise ValueError("F01 evidence is not complete")

    selection = _json(_local(recipe["bindings"]["f01_selection"]["path"]))
    completion = _json(_local(recipe["bindings"]["f01_completion"]["path"]))
    if (selection.get("status") != "FAIL"
            or completion.get("status") != "complete"
            or completion.get("u512_read") is not False
            or completion.get("u512_permission") is not False):
        raise ValueError("F02 requires the exact closed-U512 F01 Meta failure")

    split = _json(_local(recipe["bindings"]["split_freeze"]["path"]))
    folds_document = _json(_local(recipe["bindings"]["meta_folds"]["path"]))
    meta = list(map(int, split["memberships"]["meta"]))
    folds = [list(map(int, folds_document["folds"][str(index)])) for index in range(4)]
    if (len(meta) != 2048 or any(len(fold) != 512 for fold in folds)
            or {seq for fold in folds for seq in fold} != set(meta)
            or len({seq for fold in folds for seq in fold}) != 2048):
        raise ValueError("frozen Meta folds do not partition Meta2048")

    shape = (2048, STEPS)
    arrays = {
        "targets": np.load(_local(recipe["inputs"]["targets"]["path"]), mmap_mode="r"),
        "masks": np.load(_local(recipe["inputs"]["masks"]["path"]), mmap_mode="r"),
        "new_sources": np.load(_local(recipe["inputs"]["new_sources"]["path"]), mmap_mode="r"),
        "a11l": np.load(_local(recipe["inputs"]["a11l"]["path"]), mmap_mode="r"),
        "control": np.load(_local(recipe["inputs"]["control_predictions"]["path"]), mmap_mode="r"),
    }
    expected = {
        "targets": (shape + (2,), np.dtype(np.float32)),
        "masks": (shape, np.dtype(np.bool_)),
        "new_sources": (shape + (3, 2), np.dtype(np.float32)),
        "a11l": (shape + (2,), np.dtype(np.float32)),
        "control": (shape + (2,), np.dtype(np.float32)),
    }
    for name, value in arrays.items():
        expected_shape, expected_dtype = expected[name]
        if value.shape != expected_shape or value.dtype != expected_dtype:
            raise ValueError(f"invalid F02 input array {name}")

    grid = joint_grid()
    if (grid.shape != (6601, 4)
            or canonical_hash(grid.tolist()) != recipe["joint_grid"]["sha256"]
            or recipe["joint_grid"]["rows"] != 6601):
        raise ValueError("joint grid binding changed")
    for anchor in recipe["joint_grid"]["required_control_anchors"]:
        expected_anchor = np.asarray(anchor["weights"], dtype=np.float32)
        if not np.any(np.all(grid == expected_anchor, axis=1)):
            raise ValueError("frozen A16 control anchor is absent from joint grid")

    return {
        "status": "PASS",
        "recipe": recipe,
        "selection": selection,
        "completion": completion,
        "meta": meta,
        "folds": folds,
        "verified_file_bindings": len(recipe["bindings"]) if verify_files else 0,
        "run_permission": False,
        "u512_permission": False,
    }


def _cuda_device(device="cuda"):
    selected = torch.device(device)
    if selected.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("F02 learned blend selection requires CUDA")
    return selected


def empty_moments(*, device="cuda") -> dict:
    selected = _cuda_device(device)
    return {
        "sw": torch.zeros((), dtype=torch.float64, device=selected),
        "sy": torch.zeros((), dtype=torch.float64, device=selected),
        "syy": torch.zeros((), dtype=torch.float64, device=selected),
        "sp": torch.zeros(4, dtype=torch.float64, device=selected),
        "syp": torch.zeros(4, dtype=torch.float64, device=selected),
        "spp": torch.zeros((4, 4), dtype=torch.float64, device=selected),
        "rows": 0,
    }


def update_moments(moments: dict, target, sources, mask, *, device="cuda") -> None:
    """Accumulate one target's four-source moments on CUDA."""
    selected = _cuda_device(device)
    mask = np.asarray(mask, dtype=np.bool_)
    y = np.asarray(target, dtype=np.float32)
    p = np.asarray(sources, dtype=np.float32)
    if y.shape != mask.shape or p.shape != (len(mask), 4):
        raise ValueError("invalid target/source/mask shape")
    y_tensor = torch.as_tensor(np.array(y[mask], copy=True), dtype=torch.float32, device=selected).clamp(-2, 2)
    p_tensor = torch.as_tensor(np.array(p[mask], copy=True), dtype=torch.float32, device=selected).clamp(-2, 2)
    if not torch.isfinite(y_tensor).all() or not torch.isfinite(p_tensor).all():
        raise ValueError("nonfinite F02 selection input")
    y64, p64 = y_tensor.to(torch.float64), p_tensor.to(torch.float64)
    weight = y64.abs()
    moments["sw"] += weight.sum()
    moments["sy"] += (weight * y64).sum()
    moments["syy"] += (weight * y64.square()).sum()
    moments["sp"] += (weight[:, None] * p64).sum(dim=0)
    moments["syp"] += (weight[:, None] * y64[:, None] * p64).sum(dim=0)
    moments["spp"] += p64.T @ (weight[:, None] * p64)
    moments["rows"] += int(mask.sum())


def merge_moments(items: Sequence[Mapping], *, device="cuda") -> dict:
    merged = empty_moments(device=device)
    for item in items:
        for name in ("sw", "sy", "syy", "sp", "syp", "spp"):
            merged[name] += item[name]
        merged["rows"] += int(item["rows"])
    return merged


def select_grid_gpu(moments: Mapping, grid: np.ndarray | None = None, *, device="cuda") -> tuple[np.ndarray, float]:
    """Maximize final four-source WP from sufficient moments on CUDA."""
    selected = _cuda_device(device)
    grid = joint_grid() if grid is None else np.asarray(grid, dtype=np.float32)
    if grid.ndim != 2 or grid.shape[1] != 4:
        raise ValueError("joint grid must have four columns")
    weights = torch.as_tensor(grid, dtype=torch.float64, device=selected)
    sw, sy, syy = (moments[name] for name in ("sw", "sy", "syy"))
    sp = weights @ moments["sp"]
    syp = weights @ moments["syp"]
    spp = torch.einsum("ci,ij,cj->c", weights, moments["spp"], weights)
    covariance = syp - sy * sp / sw
    variance_y = syy - sy.square() / sw
    variance_p = spp - sp.square() / sw
    scores = torch.zeros_like(covariance)
    defined = (sw >= 1e-8) & (variance_y > 0) & (variance_p > 0)
    scores[defined] = covariance[defined] / torch.sqrt(variance_y * variance_p[defined])
    scores = scores.clamp(-1, 1)
    if moments["rows"] <= 0 or not torch.isfinite(scores).all():
        raise ValueError("undefined F02 grid score")
    index = int(torch.argmax(scores).item())
    return np.asarray(grid[index], dtype=np.float32), float(scores[index].item())


def _apply_joint_gpu(new_sources, a11l, position: int, weights: np.ndarray, *, device="cuda") -> np.ndarray:
    selected = _cuda_device(device)
    output = torch.empty((STEPS, TARGETS), dtype=torch.float32, device=selected)
    source = torch.as_tensor(np.array(new_sources[position], copy=True), dtype=torch.float32, device=selected)
    branch = torch.as_tensor(np.array(a11l[position], copy=True), dtype=torch.float32, device=selected)
    for target in range(TARGETS):
        columns = torch.column_stack((source[:, :, target], branch[:, target])).clamp(-2, 2)
        coefficient = torch.as_tensor(weights[target], dtype=torch.float32, device=selected)
        output[:, target] = (columns @ coefficient).clamp(-2, 2)
    return output.to("cpu").numpy().astype(np.float32, copy=False)


def _pooled_metrics(targets, masks, predictions) -> dict:
    metric = GlobalWeightedPearson()
    for position in range(len(targets)):
        metric.update(targets[position], predictions[position], masks[position])
    return metric.result()


def _moments_to_numpy(fold_moments) -> dict:
    result = {name: [] for name in ("sw", "sy", "syy", "sp", "syp", "spp", "rows")}
    for fold in range(4):
        for target in range(TARGETS):
            item = fold_moments[fold][target]
            for name in ("sw", "sy", "syy", "sp", "syp", "spp"):
                result[name].append(item[name].detach().cpu().numpy())
            result["rows"].append(item["rows"])
    return {
        "sw": np.asarray(result["sw"], np.float64).reshape(4, TARGETS),
        "sy": np.asarray(result["sy"], np.float64).reshape(4, TARGETS),
        "syy": np.asarray(result["syy"], np.float64).reshape(4, TARGETS),
        "sp": np.asarray(result["sp"], np.float64).reshape(4, TARGETS, 4),
        "syp": np.asarray(result["syp"], np.float64).reshape(4, TARGETS, 4),
        "spp": np.asarray(result["spp"], np.float64).reshape(4, TARGETS, 4, 4),
        "rows": np.asarray(result["rows"], np.int64).reshape(4, TARGETS),
    }


def _required_authorization(candidate: Mapping) -> dict:
    recipe = candidate["recipe"]
    return {
        "schema": "alpha-connectome.f02-joint-a16-authorization.v1",
        "status": "authorized",
        "run_permission": True,
        "data_access_permission": True,
        "learned_blend_fit_permission": True,
        "meta_selection_permission": True,
        "scoring_permission": False,
        "u512_permission": False,
        "submission_permission": False,
        "recipe_file_sha256": file_hash(RECIPE),
        "recipe_payload_sha256": recipe["payload_sha256"],
        "preflight_file_sha256": file_hash(PREFLIGHT),
        "f01_manifest_sha256": recipe["f01_evidence"]["manifest_sha256"],
        "meta_membership_sha256": recipe["meta_protocol"]["membership_sha256"],
    }


def inspect_execution_candidate(*, verify_files: bool = True) -> dict:
    candidate = inspect_recipe(verify_files=verify_files)
    preflight = _json(PREFLIGHT)
    if (not _payload_valid(preflight)
            or preflight.get("status") != "PASS"
            or preflight.get("fit_admissible") is not True
            or preflight.get("recipe", {}).get("sha256") != file_hash(RECIPE)
            or preflight.get("recipe", {}).get("payload_sha256") != candidate["recipe"]["payload_sha256"]):
        raise PermissionError("preflight does not admit the final F02 recipe")
    return {**candidate, "preflight": preflight}


def require_authorization(authorization: Mapping, candidate=None):
    candidate = inspect_execution_candidate() if candidate is None else candidate
    required = _required_authorization(candidate)
    if any(authorization.get(key) != value for key, value in required.items()):
        raise PermissionError("authorization does not bind the final closed-U512 F02 freeze")
    if not isinstance(authorization.get("user_command"), str) or not authorization["user_command"].strip():
        raise PermissionError("authorization must record the separate user run command")
    if not isinstance(authorization.get("authorized_utc"), str) or not authorization["authorized_utc"].strip():
        raise PermissionError("authorization must record its creation time")
    if set(authorization) != set(required) | {"user_command", "authorized_utc"}:
        raise PermissionError("authorization contains unknown or missing fields")
    from .research_scale_resources import _admitted_capability
    return _admitted_capability(file_hash(RECIPE), dict(authorization))


def _execute(candidate, authorization, guard) -> dict:
    from .research_neural import configure_runtime
    from .research_scale_resources import ScaleRunGuard

    admitted = require_authorization(authorization, candidate)
    if (type(guard) is not ScaleRunGuard or not guard.authorized
            or guard.capability.freeze_sha256 != admitted.freeze_sha256
            or guard.capability.authorization_sha256 != admitted.authorization_sha256):
        raise PermissionError("F02 execution requires its admitted transaction guard")
    output = Path(guard.directory).resolve()
    check = guard.check
    recipe = candidate["recipe"]
    started, cpu_started = time.monotonic(), time.process_time()

    with guard.stage("runtime"):
        runtime = configure_runtime("cuda")
        write_json(output / "runtime.json", runtime, exclusive=True)
        guard.seal(output / "runtime.json")

    targets = np.load(_local(recipe["inputs"]["targets"]["path"]), mmap_mode="r")
    masks = np.load(_local(recipe["inputs"]["masks"]["path"]), mmap_mode="r")
    new_sources = np.load(_local(recipe["inputs"]["new_sources"]["path"]), mmap_mode="r")
    a11l = np.load(_local(recipe["inputs"]["a11l"]["path"]), mmap_mode="r")
    control = np.load(_local(recipe["inputs"]["control_predictions"]["path"]), mmap_mode="r")
    row_by_seq = {seq: position for position, seq in enumerate(candidate["meta"])}

    with guard.stage("fold_moments"):
        fold_moments = [[empty_moments() for _ in range(TARGETS)] for _ in range(4)]
        for fold, ids in enumerate(candidate["folds"]):
            for seq in ids:
                check()
                position = row_by_seq[seq]
                for target in range(TARGETS):
                    columns = np.column_stack((
                        np.asarray(new_sources[position, :, :, target], dtype=np.float32),
                        np.asarray(a11l[position, :, target], dtype=np.float32),
                    ))
                    update_moments(
                        fold_moments[fold][target], targets[position, :, target],
                        columns, masks[position],
                    )
        packed = _moments_to_numpy(fold_moments)
        with (output / "fold_moments.npz").open("xb") as stream:
            np.savez(stream, **packed)
        guard.seal(output / "fold_moments.npz")

    with guard.stage("joint_selection"):
        predictions = np.lib.format.open_memmap(
            output / "candidate_predictions.npy", mode="w+", dtype=np.float32,
            shape=(2048, STEPS, TARGETS),
        )
        grid = joint_grid()
        fold_records = []
        for held, ids in enumerate(candidate["folds"]):
            train_folds = [fold for fold in range(4) if fold != held]
            weights, scores = [], []
            for target in range(TARGETS):
                merged = merge_moments([fold_moments[fold][target] for fold in train_folds])
                selected, score = select_grid_gpu(merged, grid)
                weights.append(selected); scores.append(score)
            weight_array = np.asarray(weights, dtype=np.float32)
            for seq in ids:
                check()
                position = row_by_seq[seq]
                predictions[position] = _apply_joint_gpu(new_sources, a11l, position, weight_array)
            fold_records.append({
                "held_fold": held,
                "joint_weights": weight_array.tolist(),
                "train_scores": scores,
                "train_folds": train_folds,
            })
        predictions.flush()
        full_weights, full_scores = [], []
        for target in range(TARGETS):
            merged = merge_moments([fold_moments[fold][target] for fold in range(4)])
            selected, score = select_grid_gpu(merged, grid)
            full_weights.append(selected); full_scores.append(score)
        candidate_record = {
            "name": "F02-JOINT-A16",
            "folds": fold_records,
            "final": {"joint_weights": np.asarray(full_weights).tolist(), "scores": full_scores},
            "grid_sha256": canonical_hash(grid.tolist()),
            "predictions_sha256": file_hash(output / "candidate_predictions.npy"),
        }
        candidate_metrics = _pooled_metrics(targets, masks, predictions)
        control_metrics = _pooled_metrics(targets, masks, control)
        delta = {
            key: candidate_metrics[key] - control_metrics[key]
            for key in ("wp", "wp_t0", "wp_t1")
        }
        passed = delta["wp"] > 0 and delta["wp_t0"] >= -0.001 and delta["wp_t1"] >= -0.001
        selection = {
            "schema": "alpha-connectome.f02-joint-a16-meta-selection.v1",
            "status": "PASS" if passed else "FAIL",
            "membership_sha256": recipe["meta_protocol"]["membership_sha256"],
            "candidate": candidate_record,
            "control": {
                "name": "A16_CONTROL_REPLAY",
                "predictions_sha256": file_hash(_local(recipe["inputs"]["control_predictions"]["path"])),
            },
            "metrics": {"candidate": candidate_metrics, "control": control_metrics},
            "delta": delta,
            "gate": {
                "mean_strictly_better": delta["wp"] > 0,
                "each_target_delta_ge_minus_001": delta["wp_t0"] >= -0.001 and delta["wp_t1"] >= -0.001,
                "u512_permission": False,
            },
            "created_utc": utc_now(),
        }
        write_json(output / "selection.json", selection, exclusive=True)
        guard.seal(output / "candidate_predictions.npy", output / "selection.json")

    with guard.stage("completion"):
        require_authorization(authorization, inspect_execution_candidate())
        write_json(output / "completion.json", {
            "status": "complete",
            "meta_gate": selection["status"],
            "u512_read": False,
            "u512_permission": False,
            "submission_permission": False,
            "wall_seconds": time.monotonic() - started,
            "cpu_seconds": time.process_time() - cpu_started,
        }, exclusive=True)
        guard.seal(output / "completion.json")
    return selection


def launch(authorization_path: Path | str):
    authorization_path = _local(authorization_path)
    authorization = _json(authorization_path)
    candidate = inspect_execution_candidate()
    capability = require_authorization(authorization, candidate)
    from .research_scale_resources import execute_evidence_transaction, windows_health_snapshot

    def probe():
        return windows_health_snapshot(EVIDENCE.parent)

    def execute(staging, registry, guard):
        require_authorization(authorization, inspect_execution_candidate())
        write_json(staging / "authorization.json", authorization, exclusive=True)
        write_json(staging / "protocol.json", {
            "recipe_file_sha256": file_hash(RECIPE),
            "recipe_payload_sha256": candidate["recipe"]["payload_sha256"],
            "authorization_sha256": file_hash(authorization_path),
            "preflight_sha256": file_hash(PREFLIGHT),
            "f01_manifest_sha256": candidate["recipe"]["f01_evidence"]["manifest_sha256"],
            "u512_permission": False,
            "submission_permission": False,
        }, exclusive=True)
        guard.seal(staging / "authorization.json", staging / "protocol.json")
        _execute(candidate, authorization, guard)

    return execute_evidence_transaction(EVIDENCE, execute, probe, capability=capability)
