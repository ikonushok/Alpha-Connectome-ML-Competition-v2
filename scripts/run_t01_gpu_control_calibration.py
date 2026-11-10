"""Run the separately frozen A16-GPU-R1 exact-U512 calibration."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.research_t01_gpu_calibration import run  # noqa: E402

if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
