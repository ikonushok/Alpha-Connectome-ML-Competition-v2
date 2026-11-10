"""Run the explicitly authorized T01 U512 diagnostic workflow."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS"):
    os.environ[name] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome import research_t01_u512_diagnostic as task  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    authorization = commands.add_parser("authorize")
    authorization.add_argument("--user-command", required=True)
    commands.add_parser("freeze")
    preflight = commands.add_parser("preflight"); preflight.add_argument("--data-path", type=Path)
    selection = commands.add_parser("select"); selection.add_argument("--data-path", type=Path)
    generation = commands.add_parser("generate-mg14-u512")
    generation.add_argument("--data-path", type=Path)
    generation.add_argument("--legacy-package", type=Path, default=task.prediction_only.LEGACY_PACKAGE)
    scoring = commands.add_parser("score-u512"); scoring.add_argument("--data-path", type=Path)
    args = parser.parse_args()
    if args.command == "authorize":
        result = task.authorize(args.user_command)
    elif args.command == "freeze":
        result = task.freeze()
    elif args.command == "preflight":
        result = task.preflight(data_path=args.data_path)
    elif args.command == "select":
        result = task.select(data_path=args.data_path)
    elif args.command == "generate-mg14-u512":
        result = task.generate_u512_mg14(data_path=args.data_path,
                                         legacy_package=args.legacy_package)
    elif args.command == "score-u512":
        result = task.score_u512(data_path=args.data_path)
    else:  # pragma: no cover
        raise AssertionError(args.command)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
