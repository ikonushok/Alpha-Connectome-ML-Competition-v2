"""Run one explicitly authorized T07 stage under the common WorkerPool."""
from pathlib import Path
import os
import sys

# Set before importing NumPy/BLAS; these are stage reservations, not time caps.
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "2"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import lightgbm  # noqa: E402,F401; Windows DLL order before telemetry's PyArrow.

from alpha_connectome.research_t07_runner import main  # noqa: E402

if __name__ == "__main__":
    main()
