"""Inspect or launch the frozen LIN + residual-GRU8 follow-up."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__" and sys.argv[1:2] in (["meta"], ["diagnostic"]):
    import lightgbm  # noqa: F401
    import torch  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.research_scale_experiment import (
    inspect_linear_residual_candidate,
    launch_linear_residual_meta,
)


def inspect_summary():
    candidate = inspect_linear_residual_candidate()
    config = candidate["config"]
    return {
        "status": config["experiment"]["status"],
        "experiment": config["experiment"]["id"],
        "recipe": config["lin_residual_gru"],
        "meta_sequences": len(candidate["memberships"]["meta"]),
        "fold_sizes": [len(fold) for fold in candidate["folds"]],
        "confirm_sequences": len(candidate["confirm"]),
        "confirm_status": config["comparable_evaluation"]["status"],
        "resource_policy": "preflight and telemetry only; no execution ceilings",
        "run_permission": False,
        "screen_permission": False,
        "confirm_permission": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("inspect")
    run = subparsers.add_parser("meta")
    run.add_argument("--freeze", type=Path, required=True)
    run.add_argument("--authorization", type=Path, required=True)
    diagnostic = subparsers.add_parser("diagnostic")
    diagnostic.add_argument("--freeze", type=Path, required=True)
    diagnostic.add_argument("--authorization", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "inspect":
        result = inspect_summary()
    else:
        result = launch_linear_residual_meta(args.freeze, args.authorization)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
