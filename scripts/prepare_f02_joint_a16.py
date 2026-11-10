"""Freeze or inspect F02-JOINT-A16 and record resource telemetry."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.f02_joint_a16 import (  # noqa: E402
    F01_EVIDENCE, PREFLIGHT, RECIPE, joint_grid, nested_to_joint,
)
from alpha_connectome.research import canonical_hash, file_hash, utc_now, write_json  # noqa: E402
from alpha_connectome.research_scale_io import verify_artifacts  # noqa: E402
from alpha_connectome.research_scale_resources import windows_health_snapshot  # noqa: E402


F01_RECIPE = ROOT / "configs/experiment_f01_a16_transfer_v1.recipe.freeze.json"
SPLIT = ROOT / "configs/experiment_f01_a16_alldata_v1.split.freeze.json"
FOLDS = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/folds.json"
PLAN = ROOT / "docs/working_plans/f02_joint_a16_20261110.md"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def bind_file(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": file_hash(path),
        "bytes": path.stat().st_size,
    }


def build_recipe() -> dict:
    manifest = verify_artifacts(F01_EVIDENCE)
    f01_recipe = read_json(F01_RECIPE)
    selection = read_json(F01_EVIDENCE / "selection.json")
    completion = read_json(F01_EVIDENCE / "completion.json")
    split = read_json(SPLIT)
    if (selection.get("status") != "FAIL"
            or completion.get("u512_read") is not False
            or completion.get("u512_permission") is not False):
        raise ValueError("F02 requires the exact closed-U512 F01 Meta failure")
    if manifest.get("status") != "completed" or manifest.get("integrity_errors"):
        raise ValueError("F01 evidence is not a clean completed evidence set")

    required = {
        "f01_selection": F01_EVIDENCE / "selection.json",
        "f01_completion": F01_EVIDENCE / "completion.json",
        "f01_manifest": F01_EVIDENCE / "artifact_manifest.json",
        "f01_manifest_digest": F01_EVIDENCE / "artifact_manifest.sha256",
        "f01_targets": F01_EVIDENCE / "meta_targets.npy",
        "f01_masks": F01_EVIDENCE / "meta_masks.npy",
        "f01_new_sources": F01_EVIDENCE / "new_a14_sources.npy",
        "f01_control_predictions": F01_EVIDENCE / "control_predictions.npy",
        "f01_recipe": F01_RECIPE,
        "split_freeze": SPLIT,
        "meta_folds": FOLDS,
        "a11l_oof": ROOT / f01_recipe["frozen_transfer_models"]["A11L_LIN_unchanged_branch"]["oof_predictions"]["path"],
        "implementation": ROOT / "src/alpha_connectome/f02_joint_a16.py",
        "prepare_cli": Path(__file__).resolve(),
        "run_cli": ROOT / "scripts/run_f02_joint_a16.py",
        "contract_tests": ROOT / "tests/test_f02_joint_a16.py",
        "data_contract": ROOT / "docs/data_contract.md",
        "repository_policy": ROOT / "AGENTS.md",
    }
    bindings = {name: bind_file(path) for name, path in required.items()}
    for name, filename in (
        ("f01_selection", "selection.json"),
        ("f01_completion", "completion.json"),
        ("f01_targets", "meta_targets.npy"),
        ("f01_masks", "meta_masks.npy"),
        ("f01_new_sources", "new_a14_sources.npy"),
        ("f01_control_predictions", "control_predictions.npy"),
    ):
        entry = manifest["files"][filename]
        if bindings[name]["sha256"] != entry["sha256"] or bindings[name]["bytes"] != entry["bytes"]:
            raise ValueError(f"F01 manifest mismatch for {filename}")

    anchors = []
    for scope, record in [
        *((f"fold{index}", value) for index, value in enumerate(selection["control"]["folds"])),
        ("final", selection["control"]["final"]),
    ]:
        for target in range(2):
            weights = nested_to_joint(
                record["a14_weights"][target], record["a16_a11l_weights"][target]
            )
            anchors.append({"scope": scope, "target": target, "weights": weights.tolist()})
    grid = joint_grid()
    result = {
        "schema": "alpha-connectome.f02-joint-a16-recipe.v1",
        "status": "FROZEN_AWAITING_SEPARATE_RUN_PERMISSION",
        "experiment_id": "F02-JOINT-A16",
        "created_utc": utc_now(),
        "run_permission": False,
        "u512_permission": False,
        "submission_permission": False,
        "task_spec": {
            "goal": "Correct the F01 greedy-objective mismatch by selecting the final four-source A16 blend jointly on unchanged Meta2048 folds.",
            "non_goals": "No G/E or residual refit, no new source predictions, no split/fold change, no U512, no second recipe, no submission.",
            "user_authority": "2026-11-10: user said 'go' after the proposed freeze/implementation step; this is not learned-fit run permission.",
            "source_of_truth": "docs/working_plans/f02_joint_a16_20261110.md and this freeze.",
            "primary_role": "agents/experiment_manager.md",
            "reviewer": "agents/leakage_reproducibility_reviewer.md",
        },
        "f01_evidence": {
            "path": F01_EVIDENCE.relative_to(ROOT).as_posix(),
            "manifest_sha256": file_hash(F01_EVIDENCE / "artifact_manifest.json"),
            "status": "completed_meta_gate_fail_u512_unread",
        },
        "observations": {
            "unit": "whole Meta sequence; rows remain in causal order",
            "targets": "float32 t0/t1, clipped to [-2,2] only by canonical scorer",
            "sources": list(("F01 A10C", "F01 A10L", "F01 LIN", "unchanged A11L-LIN")),
            "mask": "the exact saved F01 Meta mask; no new Parquet access",
        },
        "defined_method": {
            "feasible_set": "four nonnegative target-wise weights summing to one; historical A14 simplex step 0.1 crossed with A11L share step 0.01, duplicate A11L-only points removed",
            "prediction": "p_w = w0*A10C + w1*A10L + w2*LIN + w3*A11L; convexity keeps p_w within [-2,2] because every source is already clipped",
            "objective": "maximize canonical target-wise global weighted Pearson directly for final p_w; weights |clip(y,-2,2)|; float64 sufficient moments on CUDA",
            "crossfit": "for held fold k, select weights from the other three complete-sequence folds and apply once to fold k",
            "tie_break": "first maximum in the frozen grid order: smaller A11L share first, then historical A14 simplex order; unique A11L-only point last",
            "final_weights": "select once on all Meta2048 only after crossfit predictions are closed",
        },
        "assumptions": [
            "F01 source predictions, targets, masks and A11L OOF order are immutable and correctly aligned to unchanged Meta2048",
            "the four-source convex lattice is the only calibrated object; no model or source is refit",
            "float64 source moments define selection; selected float32 weights are replayed on CUDA for canonical Meta scoring",
        ],
        "joint_grid": {
            "rows": int(len(grid)),
            "columns": list(("A10C", "A10L", "LIN", "A11L")),
            "dtype": "float32",
            "sha256": canonical_hash(grid.tolist()),
            "required_control_anchors": anchors,
        },
        "inputs": {
            "targets": bindings["f01_targets"],
            "masks": bindings["f01_masks"],
            "new_sources": bindings["f01_new_sources"],
            "a11l": bindings["a11l_oof"],
            "control_predictions": bindings["f01_control_predictions"],
        },
        "meta_protocol": {
            "membership_sha256": f01_recipe["meta_protocol"]["membership_sha256"],
            "sequences": 2048,
            "folds": 4,
            "fold_size": 512,
            "metric": "canonical pooled Global WP; never average sequence WP",
            "control": "exact saved A16_CONTROL_REPLAY predictions from F01",
            "gate": "candidate mean WP strictly greater than control and each target delta >= -0.001",
            "fail_action": "stop before U512; no fallback selector or recipe amendment",
            "pass_action": "freeze joint weights, then request a separate exact U512 scoring authorization",
        },
        "exact_u512_comparison_binding": f01_recipe["exact_u512_comparison_binding"],
        "resource_policy": {
            "selection_device": "CUDA only; CPU fallback forbidden",
            "cpu_scope": "I/O, canonical scoring, orchestration and evidence sealing only",
            "monopoly": "forbidden; foreign processes are telemetry and are never stopped",
            "numeric_limits": "none invented; preflight requires valid positive resource telemetry and CUDA availability",
        },
        "artifact_lifecycle": {
            "evidence_root": "artifacts/runs/f02_joint_a16_20261110",
            "atomic": True,
            "required_evidence": [
                "authorization", "protocol", "runtime", "fold moments",
                "crossfit predictions", "selected weights", "metrics", "ledger", "manifest",
            ],
        },
        "bindings": bindings,
    }
    result["payload_sha256"] = canonical_hash(result)
    return result


def preflight() -> dict:
    from alpha_connectome.f02_joint_a16 import inspect_recipe
    inspection = inspect_recipe(verify_files=True)
    health = windows_health_snapshot(ROOT)
    reasons = []
    if health.get("gpu_available") is not True or health.get("gpu_free_bytes", 0) <= 0:
        reasons.append("CUDA GPU telemetry is unavailable")
    if health.get("ram_available_bytes", 0) <= 0:
        reasons.append("RAM telemetry is unavailable")
    if health.get("disk_free_bytes", 0) <= 0:
        reasons.append("disk telemetry is unavailable")
    result = {
        "schema": "alpha-connectome.f02-preflight.v1",
        "status": "HOLD" if reasons else "PASS",
        "created_utc": utc_now(),
        "recipe": {
            "path": RECIPE.relative_to(ROOT).as_posix(),
            "sha256": file_hash(RECIPE),
            "payload_sha256": inspection["recipe"]["payload_sha256"],
        },
        "inspection": inspection,
        "health": health,
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "torch")},
        "fit_admissible": not reasons,
        "hold_reasons": reasons,
        "note": "No exclusive lease; foreign processes are telemetry only and were not stopped.",
    }
    result["payload_sha256"] = canonical_hash(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "inspect", "preflight"))
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if args.action == "freeze":
        if RECIPE.exists():
            raise FileExistsError(RECIPE)
        recipe = build_recipe()
        write_json(RECIPE, recipe)
        print(json.dumps({
            "status": recipe["status"],
            "payload_sha256": recipe["payload_sha256"],
            "grid_rows": recipe["joint_grid"]["rows"],
            "run_permission": recipe["run_permission"],
            "u512_permission": recipe["u512_permission"],
        }, indent=2))
        return
    if args.action == "inspect":
        from alpha_connectome.f02_joint_a16 import inspect_recipe
        result = inspect_recipe(verify_files=True)
        print(json.dumps({
            "status": result["status"],
            "meta_sequences": len(result["meta"]),
            "grid_rows": result["recipe"]["joint_grid"]["rows"],
            "run_permission": result["run_permission"],
            "u512_permission": result["u512_permission"],
        }, indent=2))
        return
    result = preflight()
    if PREFLIGHT.exists() and not args.replace:
        raise FileExistsError(PREFLIGHT)
    write_json(PREFLIGHT, result)
    print(json.dumps({key: result[key] for key in ("status", "fit_admissible", "hold_reasons")}, indent=2))


if __name__ == "__main__":
    main()
