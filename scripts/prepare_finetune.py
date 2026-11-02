"""Inspect, freeze, authorize and execute one durable A02 base fit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "plan", "freeze", "authorize",
                                           "run-next-base", "generate-meta",
                                           "run-next-oof", "run-next-final",
                                           "run-u512", "publish", "status"))
    args = parser.parse_args(argv)
    from alpha_connectome import research_finetune as finetune
    actions = {
        "inspect": finetune.inspect_protocol,
        "plan": finetune.training_plan,
        "freeze": finetune.freeze,
        "authorize": finetune.authorize,
        "run-next-base": finetune.run_next_base,
        "generate-meta": finetune.generate_meta_predictions,
        "run-next-oof": finetune.run_next_oof,
        "run-next-final": finetune.run_next_final,
        "run-u512": finetune.run_u512,
        "publish": finetune.publish,
        "status": finetune.status,
    }
    result = actions[args.action]()
    if args.action == "inspect":
        result = {
            "status": "inspected",
            "membership_sha256": result["config"]["reuse"]["membership_sha256"],
            "folds_sha256": result["config"]["reuse"]["folds_sha256"],
            "u512_membership_sha256": result["u512"]["membership_sha256"],
            "base_class_counts": result["base_class_counts"],
            "g0": result["g0"], "data_opened": result["data_opened"],
            "run_permission": result["run_permission"],
        }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False,
                     default=str))


if __name__ == "__main__":
    main()
