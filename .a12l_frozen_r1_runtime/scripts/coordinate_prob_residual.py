"""Freeze, inspect, or transfer the common admission lane for A05P."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome import research_prob_resources as resources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "freeze", "transfer"))
    action = parser.parse_args().action
    if action == "status":
        result = resources.predecessor_status()
    elif action == "freeze":
        result = resources.freeze_resources()
    else:
        result = resources.transfer_common_lane()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
