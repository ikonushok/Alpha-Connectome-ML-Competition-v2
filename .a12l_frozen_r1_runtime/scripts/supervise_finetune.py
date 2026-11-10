from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.research_finetune_resources import (
    FinetuneSupervisor,
    child_main,
    freeze_resources,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="A02 external resource supervisor")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    sub.add_parser("freeze")
    sub.add_parser("claim")
    sub.add_parser("amend-binding")
    run = sub.add_parser("run")
    run.add_argument("action")
    child = sub.add_parser("child")
    child.add_argument("action")
    child.add_argument("gate")
    child.add_argument("parent_pid", type=int)
    child.add_argument("parent_created")
    child.add_argument("lease_id")
    child.add_argument("identity")
    child.add_argument("cancel")
    args = parser.parse_args()
    if args.command == "child":
        return child_main(args.action, Path(args.gate), args.parent_pid,
                          args.parent_created, args.lease_id, Path(args.identity),
                          Path(args.cancel))
    if args.command == "freeze":
        print(freeze_resources())
        return 0
    supervisor = FinetuneSupervisor()
    if args.command == "status":
        print(supervisor.status())
        return 0
    if args.command == "claim":
        print(supervisor.claim_lane())
        return 0
    if args.command == "amend-binding":
        print(supervisor.amend_binding())
        return 0
    return supervisor.launch(args.action)


if __name__ == "__main__":
    raise SystemExit(main())
