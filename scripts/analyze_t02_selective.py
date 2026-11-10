"""Freeze, inspect, run, or verify the saved-moments T02-v2 analysis."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

for name in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(name, "1")


def _print(value) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("freeze-candidate", "inspect", "authorization-context", "run", "verify"),
    )
    parser.add_argument(
        "--freeze",
        type=Path,
        default=ROOT / "configs/research_v2_t02_selective_shrink_v2.freeze.json",
    )
    parser.add_argument(
        "--authorization",
        type=Path,
        default=ROOT / "configs/research_v2_t02_selective_shrink_v2.authorization.json",
    )
    args = parser.parse_args()

    from alpha_connectome.research_t02_selective import (
        STAGE_REQUEST,
        build_freeze_candidate,
        inspect_freeze,
        live_resource_snapshot,
        run_analysis,
        verify_analysis,
    )

    if args.action == "freeze-candidate":
        _print(build_freeze_candidate())
        return
    candidate = inspect_freeze(args.freeze)
    if args.action == "inspect":
        _print({
            "status": "frozen_saved_moments_analysis_pass",
            "freeze_sha256": candidate["sha256"],
            "candidate_count": 256,
            "preflight": live_resource_snapshot("t02_selective_inspect", STAGE_REQUEST),
            "external_data_read": False,
            "u512_read": False,
            "u512_scored": False,
        })
        return
    if args.action == "authorization-context":
        _print({
            "schema": "research_v2_t02_selective_shrink_authorization_context_v1",
            "task_id": "T02-selective-shrink-v2",
            "freeze_sha256": candidate["sha256"],
            "scope": "saved Meta2048 sufficient moments only",
            "permissions_granted": False,
            "external_data_read_permission": False,
            "u512_scoring_permission": False,
        })
        return
    if args.action == "run":
        _print(run_analysis(args.authorization, args.freeze))
        return
    _print(verify_analysis(args.freeze))


if __name__ == "__main__":
    main()
