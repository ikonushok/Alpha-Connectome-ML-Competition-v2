"""Inspect or explicitly launch the final F01 transfer freeze."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.f01_runner import inspect_execution_candidate, launch  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("inspect", "run"))
    parser.add_argument("--authorization")
    args = parser.parse_args()
    if args.action == "inspect":
        candidate = inspect_execution_candidate()
        print(json.dumps({
            "status": "FROZEN_AWAITING_SEPARATE_RUN_PERMISSION",
            "base_sequences": len(candidate["memberships"]["base"]),
            "meta_sequences": len(candidate["memberships"]["meta"]),
            "run_permission": False,
            "u512_permission": False,
        }, indent=2))
        return
    if not args.authorization:
        raise PermissionError("run requires --authorization bound to the final freeze")
    print(json.dumps(launch(args.authorization), indent=2))


if __name__ == "__main__":
    main()
