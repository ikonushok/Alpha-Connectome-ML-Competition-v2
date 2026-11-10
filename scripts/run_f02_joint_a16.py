"""Inspect or explicitly launch the frozen F02 joint A16 selector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.f02_joint_a16 import inspect_execution_candidate, launch  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "run"))
    parser.add_argument("--authorization")
    args = parser.parse_args()
    if args.action == "inspect":
        candidate = inspect_execution_candidate()
        print(json.dumps({
            "status": "FROZEN_AWAITING_SEPARATE_RUN_PERMISSION",
            "meta_sequences": len(candidate["meta"]),
            "grid_rows": candidate["recipe"]["joint_grid"]["rows"],
            "run_permission": False,
            "u512_permission": False,
        }, indent=2))
        return
    if not args.authorization:
        raise PermissionError("run requires --authorization bound to the final F02 freeze")
    print(json.dumps(launch(args.authorization), indent=2))


if __name__ == "__main__":
    main()
