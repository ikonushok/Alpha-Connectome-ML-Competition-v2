"""Repository entrypoint for the fail-closed T05 runner."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.research_t05_runner import main  # noqa: E402


if __name__ == "__main__":
    main()

