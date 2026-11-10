from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"

# Required Windows host order: Torch initializes before PyArrow/ExactReader.
import torch  # noqa: E402,F401
torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    from alpha_connectome import research_a16_pair_blend as experiment
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("inspect", "freeze", "preflight", "authorize",
                                           "run-meta", "run-u512", "publish"))
    args = parser.parse_args()
    actions = {
        "inspect": experiment.inspect_sources,
        "freeze": experiment.freeze,
        "preflight": experiment.preflight,
        "authorize": experiment.authorize,
        "run-meta": experiment.run_meta,
        "run-u512": experiment.run_u512,
        "publish": experiment.publish,
    }
    print(json.dumps(actions[args.action](), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

