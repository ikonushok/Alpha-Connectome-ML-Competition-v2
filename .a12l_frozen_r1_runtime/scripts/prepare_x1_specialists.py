"""Inspect/freeze the A09/A09S branch; execution stays behind shared admission."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"

# The host requires the CUDA/CRT stack to initialize before PyArrow is imported
# transitively by the research module.
import torch  # noqa: F401,E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(
        "inspect", "activate-policy", "freeze", "authorize", "run-stage",
    ))
    parser.add_argument("--stage", choices=(
        "preparation", "A09_base", "A09_meta", "A09_oof", "A09_final",
        "A09_benchmark", "A09S_base", "A09S_meta", "A09S_oof",
        "A09S_final", "A09S_benchmark",
    ))
    args = parser.parse_args(argv)
    from alpha_connectome import research_x1_specialists as experiment

    if args.action == "inspect":
        candidate = experiment.inspect_candidate()
        result = {
            "status": "inspected",
            "config_sha256": candidate["config_sha256"],
            "membership_sha256": candidate["config"]["sources"]["membership_sha256"],
            "folds_sha256": candidate["config"]["sources"]["folds_sha256"],
            "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
            "training_u512_overlap": candidate["training_u512_overlap"],
            "policy_status": candidate["policy_status"],
            "pending_policy_status": candidate["pending_policy_status"],
            "native_status": candidate["native_status"],
            "data_opened": candidate["data_opened"],
        }
    elif args.action == "activate-policy":
        result = experiment.activate_common_policy()
    elif args.action == "freeze":
        result = experiment.freeze_candidate()
    elif args.action == "authorize":
        result = experiment.write_authorization()
    else:
        if args.stage is None:
            parser.error("run-stage requires --stage")
        result = experiment.run_stage(args.stage)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

