"""Freeze or inspect the fixed F01-control/F02 half blend."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.f03_fixed_half import (  # noqa: E402
    F01_EVIDENCE, F02_EVIDENCE, RECIPE,
)
from alpha_connectome.research import canonical_hash, file_hash, utc_now, write_json  # noqa: E402
from alpha_connectome.research_scale_io import verify_artifacts  # noqa: E402


F01_RECIPE = ROOT / "configs/experiment_f01_a16_transfer_v1.recipe.freeze.json"
F02_RECIPE = ROOT / "configs/experiment_f02_joint_a16_v1.recipe.freeze.json"
SPLIT = ROOT / "configs/experiment_f01_a16_alldata_v1.split.freeze.json"
PLAN = ROOT / "docs/working_plans/f03_fixed_half_20261110.md"
OLD_GE = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta"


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
    f01_manifest = verify_artifacts(F01_EVIDENCE)
    f02_manifest = verify_artifacts(F02_EVIDENCE)
    f01_selection = read_json(F01_EVIDENCE / "selection.json")
    f02_selection = read_json(F02_EVIDENCE / "selection.json")
    f02_completion = read_json(F02_EVIDENCE / "completion.json")
    f01_recipe = read_json(F01_RECIPE)
    f02_recipe = read_json(F02_RECIPE)
    if (f01_selection.get("status") != "FAIL"
            or f02_selection.get("status") != "FAIL"
            or f02_completion.get("u512_read") is not False
            or f02_completion.get("u512_permission") is not False):
        raise ValueError("F03 requires exact closed-U512 F01/F02 Meta failures")

    required = {
        "f01_manifest": F01_EVIDENCE / "artifact_manifest.json",
        "f01_manifest_digest": F01_EVIDENCE / "artifact_manifest.sha256",
        "f01_selection": F01_EVIDENCE / "selection.json",
        "control_meta_predictions": F01_EVIDENCE / "control_predictions.npy",
        "f02_manifest": F02_EVIDENCE / "artifact_manifest.json",
        "f02_manifest_digest": F02_EVIDENCE / "artifact_manifest.sha256",
        "f02_selection": F02_EVIDENCE / "selection.json",
        "f02_completion": F02_EVIDENCE / "completion.json",
        "f02_meta_predictions": F02_EVIDENCE / "candidate_predictions.npy",
        "f01_recipe": F01_RECIPE,
        "f02_recipe": F02_RECIPE,
        "split_freeze": SPLIT,
        "implementation": ROOT / "src/alpha_connectome/f03_fixed_half.py",
        "prepare_cli": Path(__file__).resolve(),
        "contract_tests": ROOT / "tests/test_f03_fixed_half.py",
        "plan": PLAN,
        "data_contract": ROOT / "docs/data_contract.md",
        "repository_policy": ROOT / "AGENTS.md",
    }
    for name in ("G", "E1", "E2", "E3", "E4"):
        required[f"old_{name}"] = OLD_GE / f"{name}.pt"
        required[f"new_{name}"] = F01_EVIDENCE / f"{name}.pt"
    bindings = {name: bind_file(path) for name, path in required.items()}

    for manifest, pairs in (
        (f01_manifest, (
            ("f01_selection", "selection.json"),
            ("control_meta_predictions", "control_predictions.npy"),
        )),
        (f02_manifest, (
            ("f02_selection", "selection.json"),
            ("f02_completion", "completion.json"),
            ("f02_meta_predictions", "candidate_predictions.npy"),
        )),
    ):
        for binding_name, artifact_name in pairs:
            entry = manifest["files"][artifact_name]
            binding = bindings[binding_name]
            if binding["sha256"] != entry["sha256"] or binding["bytes"] != entry["bytes"]:
                raise ValueError(f"manifest mismatch for {artifact_name}")

    old_bytes = sum(bindings[f"old_{name}"]["bytes"] for name in ("G", "E1", "E2", "E3", "E4"))
    new_bytes = sum(bindings[f"new_{name}"]["bytes"] for name in ("G", "E1", "E2", "E3", "E4"))
    sequence_prediction_bytes = 20_000 * 2 * 4
    result = {
        "schema": "alpha-connectome.f03-fixed-half-recipe.v1",
        "status": "FROZEN_NO_RUN_PERMISSION",
        "experiment_id": "F03-FIXED-HALF",
        "created_utc": utc_now(),
        "run_permission": False,
        "u512_permission": False,
        "submission_permission": False,
        "task_spec": {
            "goal": "Define the single fixed 0.5/0.5 ensemble of A16_CONTROL_REPLAY and F02-JOINT-A16 and quantify its structural execution cost.",
            "non_goals": "No coefficient search, fit, new Meta predictions, U512 read, submission build, runtime benchmark or platform claim.",
            "user_authority": "2026-11-10: user said 'go' after the proposed recipe-freeze and execution-cost check; U512 remained explicitly excluded.",
            "source_of_truth": "docs/working_plans/f03_fixed_half_20261110.md and this freeze.",
            "primary_role": "agents/experiment_manager.md",
            "reviewer": "agents/leakage_reproducibility_reviewer.md",
        },
        "parents": {
            "f01": {
                "role": "A16_CONTROL_REPLAY parent and old Base6144 G/E branch",
                "manifest_sha256": file_hash(F01_EVIDENCE / "artifact_manifest.json"),
                "meta_status": "FAIL",
            },
            "f02": {
                "role": "F02-JOINT-A16 parent and Base9920 G/E transfer branch",
                "manifest_sha256": file_hash(F02_EVIDENCE / "artifact_manifest.json"),
                "meta_status": "FAIL",
            },
        },
        "defined_method": {
            "parent_coefficients": {
                "A16_CONTROL_REPLAY": 0.5,
                "F02_JOINT_A16": 0.5,
            },
            "coefficient_selection": "none; the single 0.5/0.5 point is fixed",
            "prediction": "float32 clip(0.5 * A16_CONTROL_REPLAY + 0.5 * F02_JOINT_A16, -2, 2) on CUDA",
            "execution_order": "process one complete sequence causally; share the prefix scale route and A11L branch; evaluate old and new G/E plus their residual replays sequentially; merge the two final parent predictions",
            "state_reset": "reset every recurrent branch at each seq_ix boundary",
            "selection_provenance": "posthoc hypothesis formed after observing the F02 Meta failure; Meta2048 is development-used and provides no independent confirmation",
        },
        "meta_development_observation": {
            "status": "exploratory_replay_not_a_new_evidence_set",
            "membership_sha256": f02_recipe["meta_protocol"]["membership_sha256"],
            "candidate_wp": 0.44137358888032363,
            "control_wp": 0.43993786414265723,
            "delta_wp": 0.001435724737666344,
            "delta_t0": 0.0014839154203272753,
            "delta_t1": 0.0013875340550054127,
            "qualification": "same already-used Meta2048; coefficients were fixed before this single replay, but the hypothesis itself was formed posthoc",
        },
        "resource_cost": {
            "old_ge_checkpoint_bytes": old_bytes,
            "new_ge_checkpoint_bytes": new_bytes,
            "combined_ge_checkpoint_bytes": old_bytes + new_bytes,
            "incremental_ge_checkpoint_bytes_vs_single_branch": old_bytes,
            "one_sequence_one_parent_prediction_bytes": sequence_prediction_bytes,
            "three_sequence_prediction_arrays_bytes": 3 * sequence_prediction_bytes,
            "future_u512_candidate_prediction_file_bytes": 512 * sequence_prediction_bytes + 128,
            "execution_multipliers": {
                "prefix_scale_gate": 1,
                "ge_branch": 2,
                "residual_replay_A10C_A10L_LIN": 2,
                "independent_A11L_branch": 1,
                "final_parent_blend": 2,
                "fixed_half_merge": 1,
            },
            "shared_artifacts": "A10C/A10L/LIN/A11L model files are loaded once but A10C/A10L/LIN inference runs once per G/E branch",
            "timing_claim": "unknown until a separately authorized runtime benchmark; operation counts are structural multipliers, not a wall-time estimate",
            "peak_memory_claim": "not measured; sequential branch execution avoids requiring both full pipeline states concurrently, while exact allocator peak remains unknown",
        },
        "meta_protocol": {
            "membership_sha256": f02_recipe["meta_protocol"]["membership_sha256"],
            "metric": "canonical pooled Global WP on exact saved masks",
            "independence": "development-used; no holdout claim",
            "u512_action": "closed; requires a separate command, a dedicated runner/freeze, preflight and reviews",
        },
        "exact_u512_comparison_binding": f01_recipe["exact_u512_comparison_binding"],
        "artifact_lifecycle": {
            "evidence_root": None,
            "reason": "this step defines and inspects a recipe only; no authorized evaluation transaction exists",
            "future_rule": "a future run must use one atomic evidence set and cannot mutate F01 or F02 evidence",
        },
        "bindings": bindings,
    }
    result["payload_sha256"] = canonical_hash(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "inspect"))
    args = parser.parse_args()
    if args.action == "freeze":
        if RECIPE.exists():
            raise FileExistsError(RECIPE)
        recipe = build_recipe()
        write_json(RECIPE, recipe, exclusive=True)
        print(json.dumps({
            "status": recipe["status"],
            "payload_sha256": recipe["payload_sha256"],
            "resource_cost": recipe["resource_cost"],
            "run_permission": recipe["run_permission"],
            "u512_permission": recipe["u512_permission"],
        }, indent=2))
        return
    from alpha_connectome.f03_fixed_half import inspect_recipe
    inspected = inspect_recipe(verify_files=True)
    print(json.dumps({
        "status": inspected["status"],
        "payload_sha256": inspected["recipe"]["payload_sha256"],
        "resource_cost": inspected["recipe"]["resource_cost"],
        "run_permission": inspected["run_permission"],
        "u512_permission": inspected["u512_permission"],
    }, indent=2))


if __name__ == "__main__":
    main()
