"""Inspect, preflight, select, or evaluate frozen T02 q-lattice variants.

Static actions never resolve the external dataset.  ``run-selection`` and
``run-evaluation`` require different authorizations; U512 remains closed until
an exact post-selection evaluation freeze exists.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

# T02 is deliberately single-threaded even though the delegated cap is four.
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(name, "1")


def _print(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "inspect",
            "preflight",
            "authorization-context",
            "run-selection",
            "verify-selection",
            "evaluation-freeze",
            "inspect-evaluation",
            "evaluation-authorization-context",
            "run-evaluation",
            "verify-evaluation",
        ),
    )
    parser.add_argument(
        "--freeze",
        type=Path,
        default=REPOSITORY_ROOT / "configs/research_v2_t02_q_lattice_v1.freeze.json",
    )
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--evaluation-freeze", type=Path)
    args = parser.parse_args()

    # Preserve the established Windows DLL initialization order for data stages.
    if args.action in ("run-selection", "run-evaluation"):
        import torch  # noqa: F401

    from alpha_connectome.research_t02_q_lattice import (
        ROOT,
        STAGE_REQUESTS,
        build_evaluation_freeze,
        inspect_evaluation_freeze,
        inspect_t02_candidate,
        live_resource_snapshot,
        run_evaluation,
        run_selection,
        verify_evaluation_evidence,
        verify_selection_evidence,
    )

    if args.action == "inspect":
        candidate = inspect_t02_candidate(args.freeze)
        _print({
            "status": "candidate_metadata_pass",
            "task_id": "T02",
            "freeze_sha256": candidate["freeze_sha256"],
            "selection_sequences": len(candidate["selection_seq_ix"]),
            "evaluation_sequences": len(candidate["evaluation_seq_ix"]),
            "current_control": candidate["control"],
            "run_permission": False,
            "external_data_read": False,
            "meta_scored": False,
            "u512_scored": False,
        })
        return
    if args.action == "preflight":
        _print({name: live_resource_snapshot(name, request)
                for name, request in STAGE_REQUESTS.items()})
        return
    if args.action == "authorization-context":
        candidate = inspect_t02_candidate(args.freeze)
        _print({
            "schema": "research_v2_t02_selection_authorization_context_v1",
            "task_id": "T02",
            "freeze_sha256": candidate["freeze_sha256"],
            "selection_membership_sha256": candidate["freeze"]["memberships"]["selection_sha256"],
            "evaluation_membership_sha256": candidate["freeze"]["memberships"]["evaluation_sha256"],
            **candidate["freeze"]["data_binding"],
            "permissions_granted": False,
            "u512_scoring_permission": False,
            "external_data_read": False,
        })
        return
    if args.action == "run-selection":
        if args.authorization is None:
            parser.error("run-selection requires --authorization")
        _print(run_selection(args.authorization, freeze_path=args.freeze))
        return
    if args.action == "verify-selection":
        _print(verify_selection_evidence(args.freeze))
        return
    if args.action == "evaluation-freeze":
        _print(build_evaluation_freeze(args.freeze))
        return
    if args.evaluation_freeze is None:
        parser.error(f"{args.action} requires --evaluation-freeze")
    if args.action == "inspect-evaluation":
        candidate = inspect_evaluation_freeze(args.evaluation_freeze)
        _print({
            "status": "evaluation_candidate_metadata_pass",
            "evaluation_freeze_sha256": candidate["sha256"],
            "selected_alpha": candidate["value"]["selected_alpha"],
            "evaluation_sequences": len(candidate["value"]["evaluation_seq_ix"]),
            "u512_scoring_permission": False,
            "external_data_read": False,
        })
        return
    if args.action == "evaluation-authorization-context":
        candidate = inspect_evaluation_freeze(args.evaluation_freeze)
        _print({
            "schema": "research_v2_t02_evaluation_authorization_context_v1",
            "task_id": "T02",
            "evaluation_freeze_sha256": candidate["sha256"],
            "selected_alpha": candidate["value"]["selected_alpha"],
            "evaluation_membership_sha256": candidate["value"]["evaluation_membership_sha256"],
            **candidate["base"]["freeze"]["data_binding"],
            "permissions_granted": False,
            "external_data_read": False,
        })
        return
    if args.action == "run-evaluation":
        if args.authorization is None:
            parser.error("run-evaluation requires --authorization")
        _print(run_evaluation(args.authorization, args.evaluation_freeze))
        return
    _print(verify_evaluation_evidence(args.evaluation_freeze))


if __name__ == "__main__":
    main()

