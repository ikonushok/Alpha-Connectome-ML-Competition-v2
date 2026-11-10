"""Inspect/freeze A11C/A12C and run only explicitly authorized stages."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "8"

# Required host bootstrap order: Torch/CRT before any transitive PyArrow import.
import torch  # noqa: F401,E402
import catboost  # noqa: F401,E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("inspect", "plan-a11c", "plan-a12c", "freeze", "authorize",
                 "reconcile-policy", "run-stage"),
    )
    parser.add_argument("--stage")
    parser.add_argument("--user-command")
    parser.add_argument("--allow-owned-scratch-cleanup", action="store_true")
    args = parser.parse_args(argv)
    from alpha_connectome import research_catboost_specialists as experiment

    if args.action == "inspect":
        candidate = experiment.inspect_candidate()
        result = {
            "status": "inspected", "training_u512_overlap": 0,
            "counts": candidate["counts"], "layout_estimates": candidate["layout_estimates"],
            "native_status": candidate["native_status"],
            "admission_status": candidate["admission_status"],
            "blockers": candidate["blockers"],
            "resource_blockers": candidate["resource_blockers"],
            "resource_notes": candidate["resource_notes"],
            "data_opened": False, "fit_run": False,
        }
    elif args.action == "freeze":
        result = experiment.freeze_candidate()
    elif args.action == "authorize":
        if not args.user_command:
            parser.error("authorize requires --user-command with the exact user instruction")
        result = experiment.write_authorization(
            args.user_command,
            scratch_cleanup_permission=args.allow_owned_scratch_cleanup,
        )
    elif args.action == "reconcile-policy":
        result = experiment.reconcile_common_policy(
            "bac6c630970cdabc062b4ad0e77920637ec742d00618dc41b2fabfa029c41f1c")
    elif args.action == "run-stage":
        if not args.stage:
            parser.error("run-stage requires --stage")
        result = experiment.run_stage(args.stage)
    else:
        result = experiment.branch_plan("A11C" if args.action.endswith("a11c") else "A12C")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
