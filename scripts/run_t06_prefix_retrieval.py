"""Repository entrypoint for the fail-closed T06 runner."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.research_t06_runner import main


if __name__ == "__main__":
    main()
