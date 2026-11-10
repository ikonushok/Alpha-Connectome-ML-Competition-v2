"""Inspect or launch the exact frozen F03 runtime benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# This must precede every project import: research.py loads PyArrow on import.
import lightgbm  # noqa: E402,F401
import torch  # noqa: E402,F401

from alpha_connectome.f03_runtime_benchmark import inspect_execution_candidate, launch  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "run"))
    parser.add_argument("--authorization")
    args = parser.parse_args()
    if args.action == "inspect":
        candidate = inspect_execution_candidate()
        print(json.dumps({
            "status": "FROZEN_AWAITING_SEPARATE_RUN_PERMISSION",
            "sequences": len(candidate["recipe"]["benchmark_membership"]["seq_ix"]),
            "processed_rows": candidate["recipe"]["benchmark_membership"]["processed_rows"],
            "run_permission": False, "u512_permission": False,
        }, indent=2))
        return
    if not args.authorization:
        raise PermissionError("run requires --authorization bound to the final benchmark freeze")
    print(json.dumps(launch(args.authorization), indent=2))


if __name__ == "__main__":
    main()
