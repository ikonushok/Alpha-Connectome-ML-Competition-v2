"""Inspect, preflight, or launch the separately authorized Base6144 Fit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "preflight", "fit"), nargs="?", default="inspect")
    parser.add_argument("--authorization", type=Path, help="Separate, freeze-bound Fit authorization")
    args = parser.parse_args()
    if args.command != "fit" and args.authorization is not None:
        parser.error("--authorization is only used by fit")
    if args.command == "fit" and args.authorization is None:
        parser.error("fit requires separate authorization for the exact execution freeze")

    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    try:
        if os.name == "nt" and args.command in ("fit", "preflight"):
            # Load before PyArrow as well as Torch (Windows c10.dll bootstrap).
            import lightgbm  # noqa: F401
        from alpha_connectome import research_e10_s17 as task

        if args.command == "inspect":
            result = task.inspect()
        elif args.command == "preflight":
            result = task.preflight()
        else:
            result = task.run_fit(args.authorization)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"E10_s17: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
