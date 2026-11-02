"""Inspect, freeze, authorize and execute A03 ZERO one durable fit per process."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"

# Preserve the repository's Windows DLL/import order before PyArrow data I/O.
import lightgbm  # noqa: F401,E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "freeze", "authorize", "prepare",
                                           "run-next-oof", "run-next-final", "run-benchmark",
                                           "publish", "close", "status"))
    args = parser.parse_args(argv)
    from alpha_connectome import research_zero_residual as zero
    actions = {"inspect": zero.inspect_protocol, "freeze": zero.freeze,
               "authorize": zero.authorize, "prepare": zero.prepare,
               "run-next-oof": zero.run_next_oof, "run-next-final": zero.run_next_final,
               "run-benchmark": zero.run_benchmark, "publish": zero.publish,
               "close": zero.close_evidence, "status": zero.status}
    result = actions[args.action]()
    if args.action == "inspect":
        result = {"status": "inspected", "recipe_sha256": result["scientific_files_sha256"][
                  "configs/experiment_zero_residual_v1.toml"],
                  "membership_sha256": canonical(result["memberships"]),
                  "folds_sha256": canonical(result["folds"]),
                  "comparison_membership_sha256": result["comparison"]["membership_sha256"],
                  "data_opened": result["data_opened"], "run_permission": result["run_permission"]}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, default=str))


def canonical(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


if __name__ == "__main__":
    main()

