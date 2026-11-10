"""Build or verify the non-authorizing T02 publication freeze."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze-candidate", "verify"))
    parser.add_argument(
        "--freeze",
        type=Path,
        default=ROOT / "configs/research_v2_t02_q_lattice_v1.publication.freeze.json",
    )
    args = parser.parse_args()

    from alpha_connectome.research_t02_publication import (
        build_publication_freeze,
        verify_publication_freeze,
    )

    result = (
        build_publication_freeze()
        if args.action == "freeze-candidate"
        else verify_publication_freeze(args.freeze)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

