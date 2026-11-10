"""Fail-closed definition of the fixed F01-control/F02 half blend.

F03 contains no selector, training loop, U512 reader or launch entry point.  It
only validates the frozen parents and provides the exact CUDA blend primitive
for a future separately authorized evaluation runner.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from .research import canonical_hash, file_hash


ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "configs/experiment_f03_fixed_half_v1.recipe.freeze.json"
F01_EVIDENCE = ROOT / "artifacts/runs/f01_a16_transfer_20261109"
F02_EVIDENCE = ROOT / "artifacts/runs/f02_joint_a16_20261110"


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


def inspect_recipe(*, verify_files: bool = True) -> dict:
    """Validate the frozen definition without allocating CUDA or reading U512."""
    recipe = _json(RECIPE)
    if not _payload_valid(recipe):
        raise ValueError("F03 recipe payload changed")
    if recipe.get("status") != "FROZEN_NO_RUN_PERMISSION":
        raise ValueError("F03 recipe is not closed")
    if (recipe.get("run_permission") is not False
            or recipe.get("u512_permission") is not False
            or recipe.get("submission_permission") is not False):
        raise PermissionError("F03 freeze cannot grant execution permission")

    method = recipe.get("defined_method", {})
    coefficient = method.get("parent_coefficients")
    if coefficient != {"A16_CONTROL_REPLAY": 0.5, "F02_JOINT_A16": 0.5}:
        raise ValueError("F03 coefficients changed")
    if method.get("coefficient_selection") != "none; the single 0.5/0.5 point is fixed":
        raise ValueError("F03 must not contain a coefficient selector")

    errors = []
    for name, binding in recipe["bindings"].items():
        path = _local(binding["path"])
        if not path.is_file():
            errors.append(f"missing binding {name}")
        elif verify_files and (
            path.stat().st_size != binding["bytes"] or file_hash(path) != binding["sha256"]
        ):
            errors.append(f"changed binding {name}")
    if errors:
        raise ValueError("; ".join(errors))

    if verify_files:
        from .research_scale_io import verify_artifacts

        for name, directory in (("F01", F01_EVIDENCE), ("F02", F02_EVIDENCE)):
            manifest = verify_artifacts(directory)
            expected = recipe["parents"][name.lower()]["manifest_sha256"]
            if manifest.get("status") != "completed" or file_hash(
                directory / "artifact_manifest.json"
            ) != expected:
                raise ValueError(f"{name} evidence binding changed")

    f01_selection = _json(F01_EVIDENCE / "selection.json")
    f02_selection = _json(F02_EVIDENCE / "selection.json")
    f02_completion = _json(F02_EVIDENCE / "completion.json")
    if (f01_selection.get("status") != "FAIL"
            or f02_selection.get("status") != "FAIL"
            or f02_completion.get("u512_read") is not False
            or f02_completion.get("u512_permission") is not False):
        raise ValueError("F03 requires the exact closed-U512 F01/F02 failures")

    cost = recipe["resource_cost"]
    if (cost["old_ge_checkpoint_bytes"] <= 0
            or cost["old_ge_checkpoint_bytes"] != cost["new_ge_checkpoint_bytes"]
            or cost["combined_ge_checkpoint_bytes"]
            != cost["old_ge_checkpoint_bytes"] + cost["new_ge_checkpoint_bytes"]):
        raise ValueError("invalid F03 checkpoint accounting")
    if cost["execution_multipliers"] != {
        "prefix_scale_gate": 1,
        "ge_branch": 2,
        "residual_replay_A10C_A10L_LIN": 2,
        "independent_A11L_branch": 1,
        "final_parent_blend": 2,
        "fixed_half_merge": 1,
    }:
        raise ValueError("F03 execution accounting changed")

    return {
        "status": "PASS",
        "recipe": recipe,
        "run_permission": False,
        "u512_permission": False,
    }


def fixed_half_gpu(control, f02, *, device: str = "cuda") -> np.ndarray:
    """Apply the exact fixed float32 half blend on CUDA."""
    selected = torch.device(device)
    if selected.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("F03 research inference requires CUDA")
    left = np.asarray(control)
    right = np.asarray(f02)
    if (left.shape != right.shape or left.ndim != 2 or left.shape[1] != 2
            or left.dtype != np.float32 or right.dtype != np.float32):
        raise ValueError("F03 parents must be matching float32 [rows,2] arrays")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("F03 parent predictions must be finite")
    with torch.inference_mode():
        lhs = torch.as_tensor(np.array(left, copy=True), dtype=torch.float32, device=selected)
        rhs = torch.as_tensor(np.array(right, copy=True), dtype=torch.float32, device=selected)
        result = (np.float32(0.5) * lhs + np.float32(0.5) * rhs).clamp(-2, 2)
    return result.cpu().numpy().astype(np.float32, copy=False)
