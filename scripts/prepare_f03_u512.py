"""Freeze, inspect or preflight the single exact F03 U512 comparison."""
from __future__ import annotations
import argparse, importlib.metadata, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from alpha_connectome.f03_u512 import (PARENT, PREFLIGHT, RECIPE, REPLAY_CONTROL,
    RUNTIME_EVIDENCE, RUNTIME_RECIPE, TABLE_CONTROL, U512, inspect_recipe)
from alpha_connectome.research import canonical_hash, file_hash, utc_now, write_json
from alpha_connectome.research_scale_io import SOURCE_INDEX, SOURCE_MANIFEST, source_binding, verify_artifacts
from alpha_connectome.research_scale_resources import windows_health_snapshot

SPLIT = ROOT / "configs/experiment_f01_a16_alldata_v1.split.freeze.json"
PLAN = ROOT / "docs/working_plans/f03_u512_20261110.md"

def read(path): return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def bind(path):
    path = Path(path)
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": file_hash(path), "bytes": path.stat().st_size}

def build_recipe():
    verify_artifacts(RUNTIME_EVIDENCE)
    parent, runtime, comparison, split = map(read, (PARENT, RUNTIME_RECIPE, U512, SPLIT))
    ids = list(map(int, comparison["ordered_seq_ix"]))
    base = list(map(int, split["memberships"]["base"])); meta = list(map(int, split["memberships"]["meta"]))
    if len(ids) != 512 or canonical_hash(ids) != comparison["membership_sha256"] or set(ids) & (set(base) | set(meta)):
        raise ValueError("F03 exact U512 disjointness failed")
    replay_metrics = read(REPLAY_CONTROL / "metrics.json")
    table_metrics = read(TABLE_CONTROL / "metrics.json")
    required = {
        "parent_recipe": PARENT, "runtime_recipe": RUNTIME_RECIPE,
        "runtime_manifest": RUNTIME_EVIDENCE / "artifact_manifest.json",
        "u512_manifest": U512, "split": SPLIT,
        "replay_control_metrics": REPLAY_CONTROL / "metrics.json",
        "replay_control_predictions": REPLAY_CONTROL / "predictions.npy",
        "replay_control_moments": REPLAY_CONTROL / "moments.npz",
        "replay_control_completion": REPLAY_CONTROL / "complete.json",
        "table_control_metrics": TABLE_CONTROL / "metrics.json",
        "table_control_predictions": TABLE_CONTROL / "predictions.npy",
        "table_control_moments": TABLE_CONTROL / "moments.npz",
        "source_manifest": SOURCE_MANIFEST, "source_index": SOURCE_INDEX,
        "implementation": ROOT / "src/alpha_connectome/f03_u512.py",
        "runtime_implementation": ROOT / "src/alpha_connectome/f03_runtime_benchmark.py",
        "prepare_cli": Path(__file__).resolve(), "run_cli": ROOT / "scripts/run_f03_u512.py",
        "tests": ROOT / "tests/test_f03_u512.py", "plan": PLAN,
        "metric": ROOT / "src/alpha_connectome/metric.py", "policy": ROOT / "AGENTS.md",
    }
    result = {
        "schema": "alpha-connectome.f03-u512-freeze.v2",
        "status": "FROZEN_AWAITING_EXACT_RUN_PERMISSION", "created_utc": utc_now(),
        "experiment_id": "F03-FIXED-HALF-U512",
        "run_permission": False, "data_access_permission": False,
        "inference_permission": False, "scoring_permission": False,
        "u512_permission": False, "submission_permission": False,
        "task_spec": {
            "goal": "Score the single frozen F03 half blend once on exact ordered U512 against the frozen A16 control.",
            "non_goals": "No fit, coefficient search, second candidate, retry on failure, Screen, submission or publication.",
            "user_authority": "2026-11-10: user approved separating the CUDA replay-control from the historical table-control after the V1 fail-closed replay gate; V2 execution still requires an exact SHA-bound command.",
        },
        "parent_recipe": {"path": PARENT.relative_to(ROOT).as_posix(), "payload_sha256": parent["payload_sha256"]},
        "runtime_recipe": runtime,
        "fit_membership": base, "meta_membership": meta,
        "source_binding": source_binding(),
        "comparison": {
            "ordered_seq_ix": ids, "membership_sha256": comparison["membership_sha256"],
            "sequence_count": 512, "processed_rows": 10_240_000, "scored_rows": 10_189_312,
            "metric": comparison["metric"],
            "replay_control": {
                "name": "A16-ENS GPU calibration",
                "predictions_path": (REPLAY_CONTROL / "predictions.npy").relative_to(ROOT).as_posix(),
                "predictions_sha256": file_hash(REPLAY_CONTROL / "predictions.npy"),
                "metrics": {key: replay_metrics[key] for key in ("wp_t0", "wp_t1", "wp", "rows")},
                "metrics_sha256": file_hash(REPLAY_CONTROL / "metrics.json"),
                "moments_sha256": file_hash(REPLAY_CONTROL / "moments.npz"),
            },
            "table_control": {
                "name": "A16-ENS: A14 + A11L-LIN",
                "predictions_path": (TABLE_CONTROL / "predictions.npy").relative_to(ROOT).as_posix(),
                "predictions_sha256": file_hash(TABLE_CONTROL / "predictions.npy"),
                "metrics": {key: table_metrics[key] for key in ("wp_t0", "wp_t1", "wp", "rows")},
                "metrics_sha256": file_hash(TABLE_CONTROL / "metrics.json"),
                "moments_sha256": file_hash(TABLE_CONTROL / "moments.npz"),
            },
            "development_reused": True, "independent_holdout_claim": False,
            "control_replay_gate": "bitwise equality to GPU calibration for all 512 sequences before accepting candidate metric; displayed table delta uses the historical table-control separately",
        },
        "evidence": {"root": "artifacts/runs/f03_fixed_half_u512_v2_20261110", "atomic": True},
        "bindings": {name: bind(path) for name, path in required.items()},
    }
    result["payload_sha256"] = canonical_hash(result)
    return result

def preflight():
    inspected = inspect_recipe(verify_files=True); health = windows_health_snapshot(ROOT)
    reasons = []
    if health.get("gpu_available") is not True or health.get("gpu_free_bytes", 0) <= 0: reasons.append("CUDA unavailable")
    if health.get("ram_available_bytes", 0) <= 0 or health.get("disk_free_bytes", 0) < 100_000_000: reasons.append("resource telemetry insufficient")
    result = {
        "schema": "alpha-connectome.f03-u512-preflight.v2", "status": "HOLD" if reasons else "PASS",
        "created_utc": utc_now(),
        "recipe": {"path": RECIPE.relative_to(ROOT).as_posix(), "sha256": file_hash(RECIPE),
                   "payload_sha256": inspected["recipe"]["payload_sha256"]},
        "health": health, "u512_admissible": not reasons, "hold_reasons": reasons,
        "data_path_accessed": False,
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "pyarrow", "torch", "catboost", "lightgbm")},
    }
    result["payload_sha256"] = canonical_hash(result); return result

def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("action", choices=("freeze", "inspect", "preflight")); args = parser.parse_args()
    if args.action == "freeze":
        if RECIPE.exists(): raise FileExistsError(RECIPE)
        result = build_recipe(); write_json(RECIPE, result, exclusive=True)
    elif args.action == "inspect": result = inspect_recipe(verify_files=True)
    else:
        if PREFLIGHT.exists(): raise FileExistsError(PREFLIGHT)
        result = preflight(); write_json(PREFLIGHT, result, exclusive=True)
    payload = result.get("payload_sha256") or result.get("recipe", {}).get("payload_sha256")
    print(json.dumps({"status": result.get("status"), "u512_admissible": result.get("u512_admissible"), "payload_sha256": payload}, indent=2))
if __name__ == "__main__": main()
