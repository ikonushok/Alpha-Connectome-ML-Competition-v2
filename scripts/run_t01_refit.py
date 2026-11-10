"""Run the frozen T01-R recipe after a separately bound authorization."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

# Import-time BLAS work must not consume a future stage's CPU reservation.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.research_t01_refit_runner import inspect_authorization, run, stage_plan  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "plan", "run"), nargs="?", default="inspect")
    parser.add_argument("stage_id", nargs="?")
    parser.add_argument("--authorization", type=Path, help="Separate immutable stage execution authorization")
    parser.add_argument("--recipe", choices=("r2", "r3-sharded"), default="r2")
    args = parser.parse_args()
    command = args.command
    if args.recipe == "r3-sharded":
        from alpha_connectome import research_t01_sharded as r3

        if command == "inspect":
            result = r3.inspect()
        elif command == "plan":
            result = {"stages": r3.stage_plan(), "numerical_work": False}
        else:
            if args.stage_id is None or args.authorization is None:
                parser.error("r3 requires an explicit stage and a separate authorization")
            result = r3.run(args.stage_id, args.authorization)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif command == "inspect":
        auth = inspect_authorization() if args.authorization is None else inspect_authorization(args.authorization)
        print(json.dumps(auth, indent=2, ensure_ascii=False))
    elif command == "run":
        print(json.dumps(run(args.stage_id, authorization_path=args.authorization), indent=2, ensure_ascii=False))
    elif command == "plan":
        print(json.dumps({"stages": stage_plan(), "u512_exposed": False, "numerical_work": False}, indent=2))
