"""Freeze, authorize and run the one exact-U512 JH01 evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402,F401 -- load c10 before PyArrow on Windows

from alpha_connectome import research_joint_hidden_u512 as experiment  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("inspect", "freeze", "authorize", "score"))
    parser.add_argument("--user-command")
    args = parser.parse_args()
    if args.action == "inspect":
        inspected = experiment.inspect()
        result = {"status": "inspected", "sequences": len(inspected["ids"]),
                  "membership_sha256": experiment.U512_SHA,
                  "overlap": inspected["overlap"]}
    elif args.action == "freeze":
        result = experiment.freeze()
    elif args.action == "authorize":
        if not args.user_command:
            parser.error("--user-command is required")
        result = experiment.authorize(args.user_command)
    else:
        result = experiment.score()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

