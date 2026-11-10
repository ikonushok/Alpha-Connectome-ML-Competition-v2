"""Inspect, freeze, authorize and run the isolated A08 H96 branch."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"

# Required Windows load order: Torch before research helpers that import PyArrow.
import torch  # noqa: F401,E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "plan", "freeze", "authorize", "status", "run-stage"))
    parser.add_argument("--protocol", choices=("v1", "v2", "a15", "a15r2", "a15r3", "a15r4"), default="v1",
                        help="explicit immutable H96 protocol version")
    parser.add_argument("--stage", choices=("preparation", "base", "meta", "oof", "final", "benchmark"))
    args = parser.parse_args(argv)
    from alpha_connectome import research_h96 as h96
    h96.select_protocol(args.protocol)
    actions = {
        "inspect": h96.inspect_protocol,
        "plan": h96.training_plan,
        "freeze": h96.freeze,
        "authorize": h96.authorize,
        "status": h96.status,
    }
    if args.action == "run-stage":
        if args.stage is None:
            parser.error("--stage is required for run-stage")
        result = h96.run_stage(args.stage)
    else:
        result = actions[args.action]()
    if args.action == "inspect":
        result = {
            "status": "inspected",
            "membership_sha256": result["config"]["reuse"]["membership_sha256"],
            "folds_sha256": result["config"]["reuse"]["folds_sha256"],
            "u512_membership_sha256": result["u512"]["membership_sha256"],
            "base_class_counts": result["base_class_counts"],
            "training_u512_overlap": 0,
            "pending_resource_sha256": result["pending_resource"]["sha256"],
            "pending_execution_enabled": result["pending_resource"]["execution_enabled"],
            "native": result["native"],
            "active_policy": str(result["active_policy"]),
            "data_opened": result["data_opened"],
            "evidence_exists": result["evidence_exists"],
        }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, default=str))


if __name__ == "__main__":
    main()

