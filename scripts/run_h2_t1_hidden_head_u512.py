"""CLI for the separately guarded H2 exact-U512 development evaluation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Preserve the proven Windows DLL load order used by the frozen FAST replay.
import lightgbm  # noqa: E402,F401
import torch  # noqa: E402,F401
import catboost  # noqa: E402,F401

from alpha_connectome import research_h2_t1_hidden_head_u512 as evaluation  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "score-u512"))
    parser.add_argument("--authorization")
    args = parser.parse_args()
    if args.action == "inspect":
        protocol = evaluation.verify_protocol()
        implementation = evaluation.verify_implementation(protocol)
        print(json.dumps({
            "status": implementation["status"],
            "membership": protocol["comparison"]["membership"],
            "membership_sha256": protocol["comparison"]["membership_sha256"],
            "sequence_count": protocol["comparison"]["sequence_count"],
            "u512_permission": implementation["permissions"]["U512_read_or_score"],
        }, sort_keys=True))
        return
    result = evaluation.run_evaluation(args.authorization)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

