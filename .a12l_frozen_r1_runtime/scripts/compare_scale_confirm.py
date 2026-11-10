"""CLI for the single frozen 5+2 LIN versus P3 control comparison."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"

# Windows DLL order: LightGBM loads the system MSVC runtime required by torch.
import lightgbm  # noqa: F401,E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "run", "freeze-l08", "run-l08"))
    args = parser.parse_args()
    from alpha_connectome.research_scale_compare import (
        freeze,
        freeze_linear_residual_confirm,
        run,
        run_linear_residual_confirm,
    )
    actions = {
        "freeze": freeze,
        "run": run,
        "freeze-l08": freeze_linear_residual_confirm,
        "run-l08": run_linear_residual_confirm,
    }
    print(json.dumps(actions[args.action](), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
