"""Run the frozen T01 clean-cohort Evaluation146 confirmation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome import research_t01_evaluation146 as task  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    authorization = commands.add_parser("authorize")
    authorization.add_argument("--user-command", default=task.USER_COMMAND)
    commands.add_parser("freeze")
    preflight = commands.add_parser("preflight")
    preflight.add_argument("--data-path", type=Path)
    scoring = commands.add_parser("score")
    scoring.add_argument("--data-path", type=Path)
    commands.add_parser("verify")
    args = parser.parse_args()
    if args.command == "authorize":
        result = task.authorize(args.user_command)
    elif args.command == "freeze":
        result = task.freeze()
    elif args.command == "preflight":
        result = task.preflight(data_path=args.data_path)
    elif args.command == "score":
        result = task.score(data_path=args.data_path)
    elif args.command == "verify":
        result = task.verify()
    else:  # pragma: no cover
        raise AssertionError(args.command)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
