"""Inspect, preflight, or run the frozen T03 causal q-gate v2 experiment.

``inspect``, ``split`` and ``preflight`` never open the external dataset.
``run`` fails closed without a separate authorization bound to the exact freeze.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))


# Keep this CPU-only task below the delegated 6-thread ceiling and leave room
# for A12C/sibling work.  These variables must be set before NumPy/SciPy import.
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(name, "2")


def _print(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("split", "inspect", "preflight", "authorization-context", "run", "verify"),
    )
    parser.add_argument(
        "--freeze",
        type=Path,
        default=REPOSITORY_ROOT / "configs/research_v2_t03_q_gate_v2.freeze.json",
    )
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()

    # On this Windows environment PyArrow loaded before Torch can make c10.dll
    # fail initialization.  The data/fit path therefore preloads Torch before
    # importing project modules (which import PyArrow); static actions do not.
    if args.action == "run":
        import torch  # noqa: F401

    from alpha_connectome.research import canonical_hash, file_hash
    from alpha_connectome.research_q_gate_v2 import (
        ROOT,
        build_t03_split_document,
        inspect_t03_candidate,
        live_resource_snapshot,
        run_t03,
        verify_t03_evidence,
        _configured_train_path,
    )

    if args.action == "split":
        from alpha_connectome.research_scale_experiment import inspect_candidate

        _print(build_t03_split_document(inspect_candidate()))
        return
    if args.action == "inspect":
        candidate = inspect_t03_candidate(args.freeze)
        _print({
            "status": "candidate_metadata_pass",
            "task_id": "T03",
            "freeze_sha256": candidate["freeze_sha256"],
            "fit_sequences": len(candidate["split"]["fit_seq_ix"]),
            "evaluation_sequences": len(candidate["split"]["evaluation_seq_ix"]),
            "folds": [len(values) for values in candidate["folds"]],
            "run_permission": False,
            "external_data_read": False,
            "u512_scored": False,
        })
        return
    if args.action == "preflight":
        freeze = json.loads(args.freeze.read_text(encoding="utf-8-sig"))
        requests = freeze["resources"]["stages"]
        _print({
            name: live_resource_snapshot(ROOT, name, request)
            for name, request in requests.items()
        })
        return
    if args.action == "authorization-context":
        from alpha_connectome.research_scale_io import source_binding

        candidate = inspect_t03_candidate(args.freeze)
        config_path, train_path = _configured_train_path()
        _print({
            "task_id": "T03",
            "freeze_sha256": candidate["freeze_sha256"],
            "source_binding": source_binding(),
            "path_config_sha256": file_hash(config_path),
            "train_path": train_path,
            "base_meta_membership_sha256": canonical_hash({
                "base": candidate["split"]["fit_seq_ix"],
                "meta": candidate["split"]["evaluation_seq_ix"],
            }),
            "permissions_granted": False,
            "external_data_read": False,
        })
        return
    if args.action == "run":
        if args.authorization is None:
            parser.error("run requires --authorization")
        _print(run_t03(args.authorization, freeze_path=args.freeze))
        return
    if args.evidence is None:
        parser.error("verify requires --evidence")
    _print(verify_t03_evidence(args.evidence))


if __name__ == "__main__":
    main()
