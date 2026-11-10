"""Prepare the exact U512-clean T01-R split and recipe candidate."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.research_t01_refit import (  # noqa: E402
    finalize_gpu_revision, prepare, prepare_gpu_control_calibration, prepare_gpu_revision,
)

if __name__ == "__main__":
    command = (finalize_gpu_revision if "--finalize-gpu-revision" in sys.argv[1:]
               else prepare_gpu_control_calibration if "--gpu-control-calibration" in sys.argv[1:]
               else prepare_gpu_revision if "--gpu-revision" in sys.argv[1:] else prepare)
    print(json.dumps(command(), ensure_ascii=False, indent=2))
