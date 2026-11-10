"""CLI for the guarded joint hidden-state Meta head runner."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402,F401 -- Windows c10.dll must load before PyArrow

from alpha_connectome import research_joint_hidden_meta_head as experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("inspect", "run-meta"))
    parser.add_argument("--authorization")
    args = parser.parse_args()
    if args.action == "inspect":
        recipe = experiment.verify_recipe()
        print(json.dumps({
            "status": recipe["status"],
            "meta_sequences": len(recipe["split"]["ordered_seq_ix"]),
            "fold_counts": recipe["split"]["fold_counts"],
            "predictors_per_target": recipe["feature_contract"]["predictors_per_target"],
            "model_fit_permission": recipe["permissions"]["model_fit"],
            "u512_permission": recipe["permissions"]["u512_read_or_score"],
        }, sort_keys=True))
        return
    result = experiment.run_meta(args.authorization)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
