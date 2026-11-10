"""Prepare, inspect, run, or verify the fail-closed T04 CatBoost-GPU pilot."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _print(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "split", "project", "inspect", "freeze-candidate", "override-freeze",
            "override-authorize", "run", "resume-freeze", "resume-authorize",
            "resume", "resume2-freeze", "verify",
        ),
    )
    parser.add_argument(
        "--freeze",
        type=Path,
        default=ROOT / "configs/research_v2_t04_q_normalized_gpu_v2.freeze.json",
    )
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--user-command")
    args = parser.parse_args()

    if args.action in ("run", "resume"):
        # Preserve the established Windows native-runtime import order.
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            os.environ.setdefault(name, "2")
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        import torch  # noqa: F401
        import catboost  # noqa: F401

    from alpha_connectome.research_q_normalized import (
        build_freeze_candidate,
        build_override_authorization,
        build_override_freeze,
        build_resume_authorization,
        build_resume_freeze,
        build_resume2_freeze,
        build_split_candidate,
        inspect_candidate,
        resource_projection,
        resume_t04_meta,
        run_t04,
        verify_evidence,
    )

    if args.action == "split":
        _print(build_split_candidate())
    elif args.action == "project":
        _print(resource_projection())
    elif args.action == "inspect":
        value = inspect_candidate()
        _print({
            "status": value["status"],
            "task_id": value["task_id"],
            "blocked_dependencies": value["blocked_dependencies"],
            "dependencies": value["dependencies"],
            "projection": value["projection"],
            "external_data_read": False,
            "run_permission": False,
            "u512_scored": False,
        })
    elif args.action == "freeze-candidate":
        _print(build_freeze_candidate())
    elif args.action == "override-freeze":
        if not args.user_command:
            parser.error("override-freeze requires --user-command")
        _print(build_override_freeze(args.user_command))
    elif args.action == "override-authorize":
        if not args.user_command:
            parser.error("override-authorize requires --user-command")
        _print(build_override_authorization(args.freeze, args.user_command))
    elif args.action == "run":
        if args.authorization is None:
            parser.error("run requires --authorization")
        _print(run_t04(args.freeze, args.authorization))
    elif args.action == "resume-freeze":
        _print(build_resume_freeze())
    elif args.action == "resume2-freeze":
        _print(build_resume2_freeze())
    elif args.action == "resume-authorize":
        if not args.user_command:
            parser.error("resume-authorize requires --user-command")
        _print(build_resume_authorization(args.freeze, args.user_command))
    elif args.action == "resume":
        if args.authorization is None:
            parser.error("resume requires --authorization")
        _print(resume_t04_meta(args.freeze, args.authorization))
    else:
        if args.evidence is None:
            parser.error("verify requires --evidence")
        _print(verify_evidence(args.evidence))


if __name__ == "__main__":
    main()
