"""Freeze, authorize, run, or verify the separate exact-U512 T04 transaction."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DEFAULT_FIT = ROOT / "artifacts/runs/research_v2/T04/q_normalized_catboost_gpu_v2_20261106"
DEFAULT_FREEZE = ROOT / "configs/research_v2_t04_q_normalized_gpu_v2.u512.freeze.json"
DEFAULT_AUTHORIZATION = ROOT / "configs/research_v2_t04_q_normalized_gpu_v2.u512.authorization.json"
DEFAULT_EVIDENCE = ROOT / "artifacts/runs/research_v2/T04/q_normalized_catboost_gpu_v2_20261106_u512"


def _print(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "authorize", "run", "verify"))
    parser.add_argument("--fit-evidence", type=Path, default=DEFAULT_FIT)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--authorization", type=Path, default=DEFAULT_AUTHORIZATION)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--user-command")
    args = parser.parse_args()

    for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(name, "2")
    if args.action == "run":
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        import torch  # noqa: F401
        import catboost  # noqa: F401

    from alpha_connectome.research_q_normalized import (
        build_u512_authorization,
        build_u512_freeze,
        run_u512,
        verify_u512_evidence,
    )

    if args.action == "freeze":
        if not args.user_command:
            parser.error("freeze requires --user-command")
        _print(build_u512_freeze(args.fit_evidence, args.user_command))
    elif args.action == "authorize":
        if not args.user_command:
            parser.error("authorize requires --user-command")
        _print(build_u512_authorization(args.freeze, args.user_command))
    elif args.action == "run":
        _print(run_u512(args.freeze, args.authorization))
    else:
        _print(verify_u512_evidence(args.evidence))


if __name__ == "__main__":
    main()
