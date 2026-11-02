"""Inspect, freeze and execute the exact A00R-B final-R/U512 workflow."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "freeze", "authorize", "run-final", "run-benchmark"))
    args = parser.parse_args(argv)
    from alpha_connectome import research_a00r_b as experiment

    if args.action == "inspect":
        candidate = experiment.inspect_candidate(require_a01=False)
        result = {
            "status": "ready_to_freeze" if candidate["a01"] else "waiting_for_A01",
            "config_sha256": candidate["config_sha256"],
            "training_membership_sha256": experiment.canonical_hash(candidate["base_meta"]),
            "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
            "a01_prerequisite": candidate["a01"], "data_opened": False,
            "fit_or_scoring_run": False,
        }
    elif args.action == "freeze":
        result = experiment.freeze_candidate()
    elif args.action == "authorize":
        result = experiment.write_authorization()
    elif args.action == "run-final":
        result = experiment.run_final()
    else:
        result = experiment.run_benchmark()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
