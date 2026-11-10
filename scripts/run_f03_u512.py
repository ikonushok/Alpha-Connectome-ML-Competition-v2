"""Inspect or run the exact frozen F03 U512 comparison."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import lightgbm  # noqa: E402,F401
import torch  # noqa: E402,F401
from alpha_connectome.f03_u512 import inspect_execution_candidate, launch  # noqa: E402

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "run")); parser.add_argument("--authorization")
    args = parser.parse_args()
    if args.action == "inspect":
        value = inspect_execution_candidate()
        print(json.dumps({"status": value["recipe"]["status"], "sequences": 512,
                          "run_permission": False}, indent=2)); return
    if not args.authorization: raise PermissionError("run requires exact SHA-bound authorization")
    print(json.dumps(launch(args.authorization), indent=2))
if __name__ == "__main__": main()
