"""Inspect, freeze, authorize and run the fixed A01/A06/A07 shared branch.

The PowerShell ``parallel_worker_gate.ps1`` must run before this interpreter is
started.  This script never treats a technical worker lease as scientific fit
permission.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"

# Windows DLL order required by the shared worker policy before PyArrow data I/O.
import lightgbm  # noqa: F401,E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "freeze", "authorize", "run-stage"))
    parser.add_argument("--stage", choices=("preparation", "A01", "A06", "A07", "final", "benchmark"))
    args = parser.parse_args(argv)
    from alpha_connectome import research_shared as shared

    if args.action == "inspect":
        candidate = shared.inspect_candidate()
        result = {
            "status": "inspected",
            "config_sha256": candidate["config_sha256"],
            "membership_sha256": candidate["config"]["membership"]["membership_sha256"],
            "folds_sha256": candidate["config"]["membership"]["folds_sha256"],
            "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
            "policy_execution_enabled": candidate["policy"]["execution_enabled"],
            "policy_validation_status": candidate["policy"]["validation_status"],
            "run_permission": candidate["run_permission"],
            "data_opened": candidate["data_opened"],
        }
    elif args.action == "freeze":
        result = shared.freeze_candidate()
    elif args.action == "authorize":
        result = shared.write_authorization()
    else:
        if args.stage is None:
            parser.error("--stage is required for run-stage")
        result = shared.run_stage(args.stage)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
