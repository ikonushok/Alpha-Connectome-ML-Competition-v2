"""Freeze, inspect or preflight the feature-only F03 runtime benchmark."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.f03_runtime_benchmark import (  # noqa: E402
    F03_RECIPE, PREFLIGHT, RECIPE,
)
from alpha_connectome.research import canonical_hash, file_hash, utc_now, write_json  # noqa: E402
from alpha_connectome.research_scale_io import verify_artifacts  # noqa: E402
from alpha_connectome.research_scale_resources import windows_health_snapshot  # noqa: E402


F01 = ROOT / "artifacts/runs/f01_a16_transfer_20261109"
F02 = ROOT / "artifacts/runs/f02_joint_a16_20261110"
F01_RECIPE = ROOT / "configs/experiment_f01_a16_transfer_v1.recipe.freeze.json"
F02_RECIPE = ROOT / "configs/experiment_f02_joint_a16_v1.recipe.freeze.json"
SPLIT = ROOT / "configs/experiment_f01_a16_alldata_v1.split.freeze.json"
READER = ROOT / "configs/experiment_f01_a16_alldata_v1.reader.freeze.json"
PLAN = ROOT / "docs/working_plans/f03_runtime_benchmark_20261110.md"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def bind_file(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": file_hash(path),
            "bytes": path.stat().st_size}


def _runtime_files() -> list[Path]:
    roots = [
        ROOT / "artifacts/runs/x1_a09_a09s_20261103/A09S/base/G",
        ROOT / "artifacts/runs/x1_a09_a09s_20261103/shared_scaler",
        ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/base",
    ]
    files = [path for root in roots for path in root.rglob("*") if path.is_file()]
    files += [
        ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/gate/model.npz",
        ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/gate/protocol.json",
        ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta/scaler.npz",
        ROOT / "artifacts/runs/residual_ensemble_a14r11_20261104/meta_selection/leaders.json",
        ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/meta/selection.json",
        ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/final/full/LIN.npz",
        ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/final/full/pair_complete.json",
        ROOT / "artifacts/runs/residual_catboost_a10c_20261102/final/A10C/complete.json",
        ROOT / "artifacts/runs/residual_lgb_a10l_20261102_r2/final/A10L/complete.json",
        ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/comparable_confirm_v4/LIN.npz",
    ]
    for directory in (
        ROOT / "artifacts/runs/residual_catboost_a10c_20261102/final/A10C/attempt_003",
        ROOT / "artifacts/runs/residual_lgb_a10l_20261102_r2/final/A10L/attempt_001",
    ):
        files.extend(path for path in directory.iterdir() if path.is_file())
    return sorted(set(files))


def _membership(split: dict) -> tuple[list[int], list[int], list[int]]:
    meta = list(map(int, split["memberships"]["meta"]))
    found = {route: [] for route in range(4)}
    positions = []
    for position, seq in enumerate(meta):
        with np_load(F01 / "meta_predictions" / f"{position}.npz") as saved:
            route = int(saved["route"])
        if len(found[route]) < 2:
            found[route].append((seq, position))
        if all(len(values) == 2 for values in found.values()):
            break
    selected = [item for route in range(4) for item in found[route]]
    ids = [seq for seq, _ in selected]
    positions = [position for _, position in selected]
    routes = [route for route in range(4) for _ in range(2)]
    return ids, positions, routes


class np_load:
    def __init__(self, path):
        self.path = path
    def __enter__(self):
        import numpy as np
        self.saved = np.load(self.path, allow_pickle=False)
        return self.saved
    def __exit__(self, *_):
        self.saved.close()


def build_recipe() -> dict:
    verify_artifacts(F01); verify_artifacts(F02)
    f03 = read_json(F03_RECIPE)
    f01_recipe = read_json(F01_RECIPE)
    f02_recipe = read_json(F02_RECIPE)
    split, reader = read_json(SPLIT), read_json(READER)
    ids, positions, routes = _membership(split)
    source_map = reader["source_by_seq"]
    if any(source_map[str(seq)] != "train" for seq in ids):
        raise ValueError("benchmark membership must remain train-only")
    row_groups = {str(seq): int(reader["indices"]["train"][str(seq)]) for seq in ids}

    required = {
        "f03_recipe": F03_RECIPE, "f01_recipe": F01_RECIPE, "f02_recipe": F02_RECIPE,
        "f01_manifest": F01 / "artifact_manifest.json",
        "f02_manifest": F02 / "artifact_manifest.json",
        "split": SPLIT, "reader": READER,
        "implementation": ROOT / "src/alpha_connectome/f03_runtime_benchmark.py",
        "f03_implementation": ROOT / "src/alpha_connectome/f03_fixed_half.py",
        "a16_cuda_runtime": ROOT / "src/alpha_connectome/research_t01_gpu.py",
        "cuda_trees": ROOT / "src/alpha_connectome/research_gpu_trees.py",
        "prepare_cli": Path(__file__).resolve(),
        "run_cli": ROOT / "scripts/run_f03_runtime_benchmark.py",
        "tests": ROOT / "tests/test_f03_runtime_benchmark.py",
        "plan": PLAN, "policy": ROOT / "AGENTS.md", "data_contract": ROOT / "docs/data_contract.md",
    }
    for index, path in enumerate(_runtime_files()):
        required[f"runtime_{index:03d}"] = path
    bindings = {name: bind_file(path) for name, path in required.items()}
    new_ge = {name: bind_file(F01 / f"{name}.pt") for name in ("G", "E1", "E2", "E3", "E4")}
    new_ge["scaler"] = bind_file(F01 / "scaler.npz")
    selection = read_json(F02 / "selection.json")
    result = {
        "schema": "alpha-connectome.f03-runtime-benchmark-freeze.v3",
        "status": "FROZEN_AWAITING_SEPARATE_RUN_PERMISSION",
        "experiment_id": "F03-FIXED-HALF-RUNTIME",
        "created_utc": utc_now(),
        "run_permission": False, "data_access_permission": False,
        "benchmark_permission": False, "scoring_permission": False,
        "u512_permission": False, "submission_permission": False,
        "task_spec": {
            "goal": "Measure warm CUDA inference time and memory for the exact dual-G/E F03 graph on eight complete route-balanced Meta sequences.",
            "non_goals": "No fit, targets, metric, U512, coefficient search, submission or platform-runtime claim.",
            "user_authority": "2026-11-10: user approved the F02 joint source-axis fix and V3 freeze preparation after V2 stopped during warmup; V3 still requires a separate SHA-bound run command.",
            "primary_role": "agents/experiment_manager.md",
            "reviewer": "agents/leakage_reproducibility_reviewer.md",
        },
        "f03_recipe": {"path": F03_RECIPE.relative_to(ROOT).as_posix(),
                       "file_sha256": file_hash(F03_RECIPE),
                       "payload_sha256": f03["payload_sha256"]},
        "benchmark_membership": {
            "seq_ix": ids, "meta_positions": positions, "expected_routes": routes,
            "membership_sha256": canonical_hash(ids), "source_role": "train",
            "selection": "first two sequences of each predicted prefix route in frozen Meta order",
            "processed_rows": len(ids) * 20_000,
        },
        "data_source": {
            "resolved_path": reader["resolved_paths"]["train"],
            **reader["data_bindings"]["train"],
            "row_groups_by_seq": row_groups,
            "columns": ["seq_ix", "step_in_seq", "need_prediction", "FEATURE_NAMES"],
            "targets_read": False, "is_scored_read": False,
        },
        "parent_weights": {
            "control": read_json(F01 / "selection.json")["control"]["final"],
            "f02_joint": selection["candidate"]["final"]["joint_weights"],
            "fixed_half": [0.5, 0.5],
        },
        "new_ge": new_ge,
        "measurement_protocol": {
            "raw_cache": "preload exact feature-only sequences before model construction",
            "warmup": "one untimed prediction on the first sequence",
            "measured": "one prediction per frozen sequence in order; CUDA synchronize around each call",
            "outputs": "save control, F02 and fixed-half float32 predictions after timed inference",
            "timing": "perf_counter wall seconds; model loading, warmup and measured inference reported separately",
            "memory": "torch CUDA allocated/reserved peaks plus transaction process peak working set",
        },
        "comparison_scope": {
            "purpose": "runtime and memory only",
            "targets": False, "scoring": False, "quality_selection": False,
            "u512": False, "submission": False,
        },
        "evidence": {
            "root": "artifacts/runs/f03_fixed_half_runtime_v3_20261110",
            "atomic": True,
            "required": ["authorization", "protocol", "runtime", "input", "predictions",
                         "benchmark", "completion", "ledger", "manifest", "resource telemetry"],
        },
        "bindings": bindings,
    }
    result["payload_sha256"] = canonical_hash(result)
    return result


def preflight() -> dict:
    from alpha_connectome.f03_runtime_benchmark import inspect_recipe
    inspection = inspect_recipe(verify_files=True)
    health = windows_health_snapshot(ROOT)
    reasons = []
    if health.get("gpu_available") is not True or health.get("gpu_free_bytes", 0) <= 0:
        reasons.append("CUDA GPU telemetry unavailable")
    if health.get("ram_available_bytes", 0) <= 0:
        reasons.append("RAM telemetry unavailable")
    if health.get("disk_free_bytes", 0) <= 0:
        reasons.append("disk telemetry unavailable")
    result = {
        "schema": "alpha-connectome.f03-runtime-preflight.v3",
        "status": "HOLD" if reasons else "PASS", "created_utc": utc_now(),
        "recipe": {"path": RECIPE.relative_to(ROOT).as_posix(), "sha256": file_hash(RECIPE),
                   "payload_sha256": inspection["recipe"]["payload_sha256"]},
        "inspection": inspection, "health": health,
        "packages": {name: importlib.metadata.version(name) for name in
                     ("numpy", "pyarrow", "torch", "catboost", "lightgbm")},
        "benchmark_admissible": not reasons, "hold_reasons": reasons,
        "data_path_accessed": False,
        "note": "Foreign processes are telemetry only; no process was stopped.",
    }
    result["payload_sha256"] = canonical_hash(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "inspect", "preflight"))
    args = parser.parse_args()
    if args.action == "freeze":
        if RECIPE.exists(): raise FileExistsError(RECIPE)
        result = build_recipe(); write_json(RECIPE, result, exclusive=True)
    elif args.action == "inspect":
        from alpha_connectome.f03_runtime_benchmark import inspect_recipe
        result = inspect_recipe(verify_files=True)
    else:
        if PREFLIGHT.exists(): raise FileExistsError(PREFLIGHT)
        result = preflight(); write_json(PREFLIGHT, result, exclusive=True)
    payload = result.get("payload_sha256")
    if payload is None and isinstance(result.get("recipe"), dict):
        payload = result["recipe"].get("payload_sha256")
    summary = {key: result.get(key) for key in
               ("status", "benchmark_admissible", "hold_reasons",
                "run_permission", "u512_permission")}
    summary["payload_sha256"] = payload
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
