"""CLI for the frozen A10C/A10C-NOE residual CatBoost branch."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "8"

# Windows CRT order is part of the frozen execution contract.
import lightgbm  # noqa: F401,E402
import catboost  # noqa: F401,E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=(
        "inspect", "freeze-resources", "migrate-resources", "freeze", "authorize", "run-oof", "run-final", "run-benchmark", "publish",
    ))
    parser.add_argument("--leakage-verdict", choices=("PASS", "PASS_WITH_RISKS"))
    parser.add_argument("--validation-verdict", choices=("PASS", "PASS_WITH_RISKS"))
    args = parser.parse_args(argv)
    from alpha_connectome import research_catboost_residual as experiment

    if args.action == "freeze-resources":
        from alpha_connectome.research_catboost_resources import freeze_resources
        result = freeze_resources()
    elif args.action == "migrate-resources":
        from alpha_connectome.research_catboost_resources import migrate_resource_policy
        result = migrate_resource_policy()
    elif args.action == "inspect":
        inspected = experiment.inspect_protocol()
        result = {
            "config_sha256": experiment.file_hash(experiment.CONFIG),
            "membership_sha256": experiment.canonical_hash(inspected["memberships"]),
            "folds_sha256": experiment.canonical_hash(inspected["folds"]),
            "comparison_membership_sha256": experiment.canonical_hash(inspected["confirm"]),
            "raw_read": False,
        }
    elif args.action == "freeze":
        result = experiment.freeze()
    elif args.action == "authorize":
        if not args.leakage_verdict or not args.validation_verdict:
            parser.error("authorize requires both review verdicts")
        result = experiment.authorize(
            leakage_verdict=args.leakage_verdict, validation_verdict=args.validation_verdict,
        )
    elif args.action == "run-oof":
        result = experiment.run_oof()
    elif args.action == "run-final":
        result = experiment.run_final()
    elif args.action == "run-benchmark":
        result = experiment.run_benchmark()
    else:
        result = experiment.publish_results()
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

