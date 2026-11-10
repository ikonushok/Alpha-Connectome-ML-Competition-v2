"""CLI for the guarded H2 t1-only hidden-state ridge fit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402,F401 -- preserve the proven Windows DLL load order

from alpha_connectome import research_h2_t1_hidden_head as experiment  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("inspect", "fit-t1"))
    parser.add_argument("--authorization")
    args = parser.parse_args()
    if args.action == "inspect":
        recipe = experiment.verify_recipe()
        route = experiment.verify_route_acceptance(recipe)
        invariant = experiment.verify_u512_invariant(recipe)
        implementation = experiment.verify_implementation(recipe, route)
        print(json.dumps({
            "status": implementation["status"],
            "experiment_id": recipe["experiment_id"],
            "target": recipe["model"]["trained_target_indices"],
            "fit_count": recipe["model"]["fit_count"],
            "route": route["accepted_route"],
            "common_control_membership": invariant["invariant"]["membership"],
            "common_control_membership_sha256": invariant["invariant"]["membership_sha256"],
            "fit_permission": implementation["permissions"]["model_fit"],
            "u512_permission": implementation["permissions"]["U512_read_or_score"],
        }, sort_keys=True))
        return
    result = experiment.run_fit(args.authorization)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

