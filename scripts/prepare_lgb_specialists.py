"""Inspect/freeze A11L/A12L and run only explicitly admitted stages."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"

# Required host bootstrap: Torch/CUDA first, LightGBM before PyArrow transitively.
import torch  # noqa: F401,E402
torch.set_num_threads(4)
import lightgbm  # noqa: F401,E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(
        "inspect", "freeze", "authorize", "reconcile-policy", "run-stage",
    ))
    parser.add_argument("--stage")
    parser.add_argument("--previous-policy-sha")
    parser.add_argument("--user-command")
    args = parser.parse_args(argv)
    from alpha_connectome import research_lgb_specialists as experiment

    if args.action == "inspect":
        inspected = experiment.inspect_candidate()
        result = {
            "status": "inspected",
            "membership_sha256": inspected["membership_sha256"],
            "folds_sha256": inspected["folds_sha256"],
            "comparison_membership_sha256": inspected["comparison_membership_sha256"],
            "training_u512_overlap": inspected["training_u512_overlap"],
            "ancestor_status": inspected["ancestor_status"],
            "a11_ancestor_status": inspected["a11_ancestor_status"],
            "worker_status": inspected["worker_status"],
            "max_a12l_spool_bytes": inspected["max_a12l_spool_bytes"],
            "activation_profile": str(inspected["activation_path"].relative_to(experiment.ROOT)),
            "data_opened": False,
        }
    elif args.action == "freeze":
        result = experiment.freeze_candidate()
    elif args.action == "authorize":
        if not args.user_command:
            parser.error("authorize requires --user-command with the exact post-freeze instruction")
        result = experiment.write_authorization(args.user_command)
    elif args.action == "reconcile-policy":
        if not args.previous_policy_sha:
            parser.error("reconcile-policy requires --previous-policy-sha")
        result = experiment.reconcile_common_policy(args.previous_policy_sha)
    else:
        if not args.stage:
            parser.error("run-stage requires --stage")
        result = experiment.run_stage(args.stage)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

