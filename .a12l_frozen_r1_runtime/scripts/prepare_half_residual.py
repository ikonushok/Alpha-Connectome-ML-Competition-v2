"""Inspect, freeze, authorize and replay frozen A04/A04-NOE HALF."""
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

from alpha_connectome import research_half_residual as experiment  # noqa: E402


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "inspect", "freeze", "authorize",
                                           "meta", "u512"))
    args = parser.parse_args(argv)
    if args.action == "inspect":
        candidate = experiment.inspect_candidate(require_sources=False)
        result = {
            "status": "ready_to_freeze" if candidate["sources"] else "waiting_for_prerequisites",
            "variants": list(experiment.VARIANTS), "beta": [.5, .5], "new_fits": 0,
            "membership_sha256": experiment.canonical_hash(candidate["memberships"]),
            "folds_sha256": experiment.canonical_hash(candidate["folds"]),
            "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
            "data_opened": False,
        }
    else:
        actions = {
            "status": experiment.status, "freeze": experiment.freeze_candidate,
            "authorize": experiment.write_authorization, "meta": experiment.run_meta,
            "u512": experiment.run_u512,
        }
        result = actions[args.action]()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
