"""Inspect the closed F01 transfer recipe or record a read-only preflight."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.f01_transfer import RECIPE, inspect_recipe  # noqa: E402
from alpha_connectome.research import file_hash, utc_now, write_json  # noqa: E402
from alpha_connectome.research_scale_resources import windows_health_snapshot  # noqa: E402


PREFLIGHT = ROOT / "configs/experiment_f01_a16_transfer_v1.preflight.json"
ANCESTOR_LEDGER = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta/ledger.jsonl"


def _historical_resources(path: Path) -> dict:
    closing = None
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("event") == "closing_resources":
                closing = row["sample"]
    if closing is None:
        raise ValueError("historical resource evidence has no closing sample")
    return {
        "ledger_path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "ledger_sha256": file_hash(path),
        "observed_peak_ram_bytes": int(closing["peak_ram_bytes"]),
        "observed_run_disk_bytes": int(closing["run_disk_bytes"]),
        "observed_gpu_total_bytes": int(closing["health"]["gpu_total_bytes"]),
    }


def preflight() -> dict:
    inspection = inspect_recipe(verify_files=True)
    health = windows_health_snapshot(ROOT)
    historical = _historical_resources(ANCESTOR_LEDGER)
    reasons = []
    if health["ram_available_bytes"] < historical["observed_peak_ram_bytes"]:
        reasons.append("available RAM is below the observed ancestor peak")
    if health["disk_free_bytes"] < historical["observed_run_disk_bytes"]:
        reasons.append("free disk is below the observed ancestor run size")
    if not health["gpu_available"]:
        reasons.append("CUDA GPU telemetry is unavailable")
    result = {
        "schema": "alpha-connectome.f01-preflight.v1",
        "status": "HOLD" if reasons else "PASS",
        "created_utc": utc_now(),
        "recipe": {
            "path": str(RECIPE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": file_hash(RECIPE),
            "payload_sha256": json.loads(RECIPE.read_text(encoding="utf-8"))["payload_sha256"],
        },
        "inspection": inspection,
        "health": health,
        "historical_lower_bound": historical,
        "packages": {
            name: importlib.metadata.version(name) for name in
            ("numpy", "pyarrow", "torch", "catboost", "lightgbm")
        },
        "fit_admissible": not reasons,
        "hold_reasons": reasons,
        "note": "Foreign processes are telemetry only; no process was stopped.",
    }
    result["payload_sha256"] = __import__("alpha_connectome.research", fromlist=["canonical_hash"]).canonical_hash(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("inspect", "preflight"))
    parser.add_argument("--replace", action="store_true", help="replace the prior telemetry snapshot")
    args = parser.parse_args()
    if args.action == "inspect":
        print(json.dumps(inspect_recipe(verify_files=True), indent=2))
        return
    result = preflight()
    if PREFLIGHT.exists() and not args.replace:
        raise FileExistsError(f"preflight already exists: {PREFLIGHT}")
    write_json(PREFLIGHT, result)
    print(json.dumps({key: result[key] for key in ("status", "fit_admissible", "hold_reasons")}, indent=2))


if __name__ == "__main__":
    main()
