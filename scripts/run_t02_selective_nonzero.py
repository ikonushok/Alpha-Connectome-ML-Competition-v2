"""Select, evaluate, verify, and publish one forced-nonzero T02 policy."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for name in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(name, "1")


def _print(value) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "selection-freeze-candidate", "inspect-selection", "run-selection",
            "verify-selection", "evaluation-freeze-candidate",
            "inspect-evaluation", "run-evaluation", "verify-evaluation",
            "publication-freeze-candidate", "verify-publication",
        ),
    )
    parser.add_argument(
        "--selection-freeze", type=Path,
        default=ROOT
        / "configs/research_v2_t02_selective_nonzero_u512_v1.selection.freeze.json",
    )
    parser.add_argument(
        "--selection-authorization", type=Path,
        default=ROOT
        / "configs/research_v2_t02_selective_nonzero_u512_v1.selection.authorization.json",
    )
    parser.add_argument(
        "--evaluation-freeze", type=Path,
        default=ROOT
        / "configs/research_v2_t02_selective_nonzero_u512_v1.r2.evaluation.freeze.json",
    )
    parser.add_argument(
        "--evaluation-authorization", type=Path,
        default=ROOT
        / "configs/research_v2_t02_selective_nonzero_u512_v1.r2.evaluation.authorization.json",
    )
    parser.add_argument(
        "--publication-freeze", type=Path,
        default=ROOT
        / "configs/research_v2_t02_selective_nonzero_u512_v1.r2.publication.freeze.json",
    )
    args = parser.parse_args()

    if args.action == "run-evaluation":
        import torch  # noqa: F401

    from alpha_connectome.research_t02_selective_nonzero import (
        build_evaluation_freeze_candidate,
        build_publication_freeze_candidate,
        build_selection_freeze_candidate,
        inspect_evaluation_freeze,
        inspect_selection_freeze,
        run_evaluation,
        run_selection,
        verify_evaluation,
        verify_publication,
        verify_selection,
    )

    if args.action == "selection-freeze-candidate":
        _print(build_selection_freeze_candidate())
    elif args.action == "inspect-selection":
        value = inspect_selection_freeze(args.selection_freeze)
        _print({"status": "selection_freeze_pass", "freeze_sha256": value["sha256"]})
    elif args.action == "run-selection":
        _print(run_selection(args.selection_authorization, args.selection_freeze))
    elif args.action == "verify-selection":
        _print(verify_selection(args.selection_freeze))
    elif args.action == "evaluation-freeze-candidate":
        _print(build_evaluation_freeze_candidate())
    elif args.action == "inspect-evaluation":
        value = inspect_evaluation_freeze(args.evaluation_freeze)
        _print({
            "status": "evaluation_freeze_pass",
            "freeze_sha256": value["sha256"],
            "worker_processes": 4,
            "ram_bytes": 8 * 1024**3,
        })
    elif args.action == "run-evaluation":
        _print(run_evaluation(
            args.evaluation_authorization, args.evaluation_freeze
        ))
    elif args.action == "verify-evaluation":
        _print(verify_evaluation(args.evaluation_freeze))
    elif args.action == "publication-freeze-candidate":
        _print(build_publication_freeze_candidate())
    else:
        _print(verify_publication(args.publication_freeze))


if __name__ == "__main__":
    main()
